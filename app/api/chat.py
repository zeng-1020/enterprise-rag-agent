"""SSE 流式对话接口。

协议（每个 SSE 事件的 ``data`` 均为 JSON，UTF-8 编码）：

- ``status``: 内部流程状态
  ``{"node": "retrieve", "message": "正在检索知识库…"}``
- ``answer``: 大模型输出增量
  ``{"delta": "年假"}``；前端按顺序拼接即可得到完整答案
- ``done``: 本轮结束
  ``{"thread_id": "...", "dept_id": "...", "is_relevant": "YES", "retry_count": 0,
  "query_condensed": false, "context_usage": {...}, "history_summarized_turns": 0,
  "timed_out": false, "citations": [...], "citation_status": "mapped",
  "retrieval_runs": [...], "timing": {...}}``；超时降级时 ``timed_out=true``，
  会话累计字符超限时直接返回提醒并带 ``window_limit_exceeded=true``
- ``error``: 服务端异常
  ``{"message": "服务处理失败，请稍后重试"}``

说明：
- 客户端 ``thread_id`` 仅在同一账号、角色和生效部门内复用检查点；
- 事件由 LangGraph ``astream_events`` 驱动：节点开始/结束时推送 status，
  generate 节点调用 ``llm.astream``，其 token 增量推送为 answer；
- 每轮最多 60 秒，单次评估最多 12 秒，可分别通过环境变量配置；
- 同一会话累计用户提问与助手回答字符超过 ``CONVERSATION_MAX_CHARS``
  （默认 6000）时，不执行 Agent 图，直接提醒用户开启新一轮对话。
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from app.agent.graph import build_thread_config
from app.agent.state import AgentState, create_initial_state
from app.agent.stream import count_conversation_chars, stream_agent_events
from app.api.auth import CurrentUser, get_current_user
from app.api.deps import get_agent_graph
from app.config import settings
from app.core.tenant import normalize_dept_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["对话"])

# 仅在本进程事件循环中访问。相同会话的并发写会覆盖彼此的检查点。
_active_turns: set[str] = set()


def _scoped_config(user: CurrentUser, dept_id: str, thread_id: str) -> dict[str, Any]:
    """用已校验的账号及生效部门划分历史。旧的裸会话号没有归属，不自动读取。"""
    identity = json.dumps(
        [user.username, user.account_created_at, user.role, normalize_dept_id(dept_id), thread_id],
        ensure_ascii=False, separators=(",", ":"),
    )
    internal_id = "chat:v2:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return build_thread_config(internal_id)

# 会话累计字符达到上限时的提醒文案（前端“新对话”按钮会创建新的 thread_id）
WINDOW_LIMIT_REMINDER = (
    "本轮对话已达到 {limit} 字符上限，请点击“新对话”开启新一轮会话后再提问。"
)


class ChatRequest(BaseModel):
    """对话请求体。

    ``dept_id`` 仅对管理员生效：管理员可指定任意部门；
    员工即使传入也会被服务端强制替换为 Token 中的部门。
    """

    dept_id: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "部门 ID。管理员必须指定；员工无需填写，"
            "填写了也会被忽略并强制使用登录账号所属部门"
        ),
    )
    thread_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="当前账号与部门内的会话 ID，服务端派生检查点主键",
    )
    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="用户问题",
    )

    @field_validator("thread_id", "question")
    @classmethod
    def _strip_and_validate(cls, value: str) -> str:
        """去掉首尾空白，并拒绝纯空白字符串。"""
        normalized = value.strip()
        if not normalized:
            raise ValueError("不能为空或仅包含空白字符")
        return normalized

    @field_validator("dept_id")
    @classmethod
    def _strip_optional_dept(cls, value: str | None) -> str | None:
        """dept_id 可选；去空白并统一小写，空字符串转为 None。

        最终边界由鉴权层决定：员工强制使用 Token 内部门，
        管理员使用这里传入的部门。
        """
        if value is None or not value.strip():
            return None
        return normalize_dept_id(value)


@router.post(
    "/chat",
    summary="流式问答（SSE）",
    response_description="text/event-stream",
)
async def chat(
    payload: ChatRequest,
    current_user: CurrentUser = Depends(get_current_user),
    graph: CompiledStateGraph = Depends(get_agent_graph),
) -> EventSourceResponse:
    """以 Server-Sent Events 流式返回问答过程与最终答案。

    使用 ``POST`` 而非浏览器原生 ``EventSource``（其只支持 GET），
    前端应通过 ``fetch`` + ``ReadableStream`` 消费。

    租户边界以 Token 为准：
    - 员工：忽略请求体中的 ``dept_id``，强制使用 Token 内的部门；
    - 管理员：必须显式指定 ``dept_id``，允许切换部门。
    """
    if current_user.role == "admin":
        if not payload.dept_id:
            raise HTTPException(
                status_code=400,
                detail="管理员调用对话接口时必须指定 dept_id",
            )
        dept_id = payload.dept_id
    else:
        if not current_user.dept_id:
            # get_current_user 已保证员工 Token 含部门，这里仅作防御
            raise HTTPException(status_code=401, detail="登录凭证缺少部门信息")
        dept_id = normalize_dept_id(current_user.dept_id)
        if payload.dept_id and payload.dept_id != dept_id:
            logger.warning(
                "已忽略员工越权 dept_id：username=%s, requested=%s, forced=%s",
                current_user.username,
                payload.dept_id,
                dept_id,
            )

    config = _scoped_config(current_user, dept_id, payload.thread_id)
    initial_state = create_initial_state(
        payload.question,
        dept_id,
        role=current_user.role,
    )

    return EventSourceResponse(
        _stream_chat(graph, initial_state, config, payload.thread_id),
        # 定期发送注释帧，避免代理/网关在长 LLM 调用期间断开连接
        ping=15,
    )


async def _stream_chat(
    graph: CompiledStateGraph,
    initial_state: AgentState,
    config: dict[str, Any],
    public_thread_id: str,
) -> AsyncIterator[dict[str, str]]:
    """在流的生命周期内独占会话，字符检查和图执行使用同一份隔离配置。"""
    key = config["configurable"]["thread_id"]
    if key in _active_turns:
        yield _sse("error", {"message": "该会话正在回答上一条问题，请稍后重试"})
        return
    _active_turns.add(key)
    try:
        window_chars = await _count_window_chars(graph, config, initial_state["question"])
        if window_chars > settings.conversation_max_chars:
            async for event in _stream_window_limit(
                public_thread_id, initial_state["dept_id"], window_chars
            ):
                yield event
            return

        async for event, data in stream_agent_events(graph, initial_state, config):
            if event == "done":
                data["thread_id"] = public_thread_id
            yield _sse(event, data)
    except Exception:
        logger.exception("会话处理失败")
        yield _sse("error", {"message": "服务处理失败，请稍后重试"})
    finally:
        _active_turns.discard(key)


async def _count_window_chars(
    graph: CompiledStateGraph,
    config: dict[str, Any],
    question: str,
) -> int:
    """统计会话已有消息与当前问题的累计字符数。"""
    snapshot = await graph.aget_state(config)
    values = getattr(snapshot, "values", None) or {}
    messages = values.get("messages") or []
    return count_conversation_chars(messages) + len(question)


async def _stream_window_limit(
    thread_id: str,
    dept_id: str,
    window_chars: int,
) -> AsyncIterator[dict[str, str]]:
    """会话累计字符超限时，直接以 SSE 返回提醒，不执行 Agent 图。"""
    reminder = WINDOW_LIMIT_REMINDER.format(limit=settings.conversation_max_chars)
    yield _sse(
        "status",
        {"node": "window_limit", "message": "本轮对话已达到字符上限"},
    )
    yield _sse("answer", {"delta": reminder})
    yield _sse(
        "done",
        {
            "thread_id": thread_id,
            "dept_id": dept_id,
            "is_relevant": "NO",
            "retry_count": 0,
            "query_condensed": False,
            "context_usage": {},
            "history_summarized_turns": 0,
            "timed_out": False,
            "window_limit_exceeded": True,
            "window_chars": window_chars,
            "window_limit": settings.conversation_max_chars,
            "citations": [],
            "invalid_citations": [],
            "citation_status": "none",
            "retrieval_runs": [],
            "repeated_query": False,
            "timing": {},
        },
    )


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    """构造 sse-starlette 可识别的事件字典。"""
    return {
        "event": event,
        "data": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
    }
