"""SSE 流式对话接口。

协议（每个 SSE 事件的 ``data`` 均为 JSON，UTF-8 编码）：

- ``status``: 内部流程状态
  ``{"node": "retrieve", "message": "正在检索知识库…"}``
- ``answer``: 大模型输出增量
  ``{"delta": "年假"}``；前端按顺序拼接即可得到完整答案
- ``done``: 本轮结束
  ``{"thread_id": "...", "dept_id": "...", "is_relevant": "YES", "retry_count": 0,
  "query_condensed": false, "context_usage": {...}}``；
  ``context_usage`` 是本轮上下文预算的观测信息（保留/裁剪块数、Token 用量）
- ``error``: 服务端异常
  ``{"message": "服务处理失败，请稍后重试"}``

说明：
- ``thread_id`` 通过 ``configurable.thread_id`` 传给 Checkpointer，
  同一 thread_id 的多轮请求会复用同一份持久化状态；
- 事件由 LangGraph ``astream_events`` 驱动：节点开始/结束时推送 status，
  generate 节点调用 ``llm.astream``，其 token 增量推送为 answer。
"""

from __future__ import annotations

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
from app.agent.stream import stream_agent_events
from app.api.auth import CurrentUser, get_current_user
from app.api.deps import get_agent_graph
from app.core.tenant import normalize_dept_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["对话"])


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
        description="会话/线程 ID，作为 Checkpointer 的 thread_id",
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

    # thread_id 是 Checkpointer 的状态主键，必须随每次调用传入
    config = build_thread_config(payload.thread_id)
    initial_state = create_initial_state(
        payload.question,
        dept_id,
        role=current_user.role,
    )

    return EventSourceResponse(
        _stream_chat(graph, initial_state, config),
        # 定期发送注释帧，避免代理/网关在长 LLM 调用期间断开连接
        ping=15,
    )


async def _stream_chat(
    graph: CompiledStateGraph,
    initial_state: AgentState,
    config: dict[str, Any],
) -> AsyncIterator[dict[str, str]]:
    """消费共享事件流，封装为自研 SSE 协议（status / answer / done / error）。"""
    async for event, data in stream_agent_events(graph, initial_state, config):
        yield _sse(event, data)


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    """构造 sse-starlette 可识别的事件字典。"""
    return {
        "event": event,
        "data": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
    }
