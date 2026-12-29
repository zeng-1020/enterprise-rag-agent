"""LangGraph 执行事件 → 应用层事件流。

``/api/chat`` 通过本模块消费图执行事件；后续如需新增其他协议出口
（例如工作流平台、消息网关），可直接复用同一份事件流：
只有“如何封装”不同，没有任何一份 RAG 逻辑被复制。

单轮超时：
- 整轮执行（补全、检索、评估、改写、生成）统一受
  ``CHAT_TURN_TIMEOUT_SECONDS``（默认 60s）约束；
- 单次相关性评估另受 ``EVALUATE_TIMEOUT_SECONDS``（默认 12s）约束。
- 超时后按阶段返回分层降级回答，并正常发出 ``done``（``timed_out=true``）。

产出的事件均为 ``(event, payload)`` 二元组：

- ``("status", {"node": ..., "message": ...})``：内部流程状态
- ``("answer", {"delta": ...})``：大模型输出增量（含超时降级文案）
- ``("done", {...})``：本轮结束，携带 thread_id / 相关性 / 重试次数等
- ``("error", {"message": ...})``：服务端异常（仅在流已经开始后出现）

注意：``error`` 之后不会再产出 ``done``。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from openai import APITimeoutError

from app.agent.citations import align_sources, source_label
from app.agent.state import AgentState
from app.config import settings
from app.core.hybrid import RetrievalUnavailable

logger = logging.getLogger(__name__)

# 节点开始时的状态提示
NODE_START_STATUS = {
    "summarize": "正在整理对话上下文…",
    "condense": "正在结合对话上下文理解问题…",
    "retrieve": "正在检索知识库…",
    "evaluate": "正在评估检索结果的相关性…",
    "generate": "正在生成答案…",
    "abstain": "未找到足够相关资料，正在返回兜底说明…",
}

# 单轮超时降级文案
TIMEOUT_PARTIAL_NOTICE = (
    "\n\n（回答超时，以上为部分内容，请稍后重试或缩小问题范围。）"
)
TIMEOUT_DEGRADED_PREFIX = (
    "本轮处理超时，未能生成完整回答。以下检索片段尚未完成核对，请以原文为准。\n\n"
)
TIMEOUT_FALLBACK_MESSAGE = (
    "本轮处理超时，请稍后重试；若问题较复杂，可尝试缩小问题范围或换一种问法。"
)
TIMEOUT_EXCERPT_MAX_BLOCKS = 3
TIMEOUT_EXCERPT_BLOCK_CHARS = 300

# rewrite 节点带重试序号，单独处理
REWRITE_NODE = "rewrite"

_NODE_NAMES = {
    "summarize",
    "condense",
    "retrieve",
    "evaluate",
    "rewrite",
    "generate",
    "abstain",
}

__all__ = [
    "NODE_START_STATUS",
    "REWRITE_NODE",
    "TIMEOUT_DEGRADED_PREFIX",
    "TIMEOUT_FALLBACK_MESSAGE",
    "TIMEOUT_PARTIAL_NOTICE",
    "build_timeout_degraded_answer",
    "count_conversation_chars",
    "stream_agent_events",
]


async def stream_agent_events(
    graph: CompiledStateGraph,
    initial_state: AgentState,
    config: dict[str, Any],
    *,
    timeout_seconds: float | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """消费 ``graph.astream_events``，转换为应用层事件。

    Args:
        graph: lifespan 托管的已编译 Agent 图。
        initial_state: 单轮初始状态，见 :func:`app.agent.state.create_initial_state`。
        config: 运行配置，必须包含 ``configurable.thread_id``。
        timeout_seconds: 单轮超时时间；为空时读取
            ``settings.chat_turn_timeout_seconds``。

    Yields:
        ``(event, payload)`` 元组，event 取值 ``status`` / ``answer`` /
        ``done`` / ``error``。
    """
    limit = (
        settings.chat_turn_timeout_seconds
        if timeout_seconds is None
        else timeout_seconds
    )
    answer_started = False
    started = time.perf_counter()
    first_answer_ms: float | None = None
    node_times: dict[str, float] = {}
    node_starts: dict[str, float] = {}
    rewrite_attempt = 0
    interrupted_node: str | None = None
    thread_id = config.get("configurable", {}).get("thread_id", "")
    final_values: dict[str, Any] | None = None

    def finish(values: dict[str, Any], *, timed_out: bool) -> dict[str, Any]:
        payload = _build_done_payload(
            config, initial_state, values, rewrite_attempt, timed_out=timed_out
        )
        payload["timing"] = {
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
            "first_answer_ms": first_answer_ms,
            "nodes_ms": {name: round(ms, 1) for name, ms in node_times.items()},
            "interrupted_node": interrupted_node,
        }
        return payload

    try:
        yield (
            "status",
            {"node": "start", "message": "已连接，正在处理问题…"},
        )

        try:
            async with asyncio.timeout(limit):
                async for event in graph.astream_events(
                    initial_state,
                    config=config,
                    version="v2",
                ):
                    kind = event.get("event")
                    metadata = event.get("metadata") or {}
                    node = metadata.get("langgraph_node")
                    event_name = event.get("name")
                    # v2 根图结束事件已经携带完整状态。同一次成功执行无需再从
                    # SQLite 反序列化全部检查点，也不会读到其他轮次的最终输出。
                    if kind == "on_chain_end" and event.get("parent_ids") == []:
                        output = (event.get("data") or {}).get("output")
                        if (isinstance(output, dict)
                                and output.get("turn_id") == initial_state["turn_id"]
                                and output.get("dept_id") == initial_state["dept_id"]
                                and "messages" in output and "is_relevant" in output):
                            final_values = output
                    if event_name == node and node in _NODE_NAMES:
                        if kind == "on_chain_start":
                            node_starts[node] = time.perf_counter()
                        elif kind == "on_chain_end" and node in node_starts:
                            elapsed = (time.perf_counter() - node_starts.pop(node)) * 1000
                            node_times[node] = node_times.get(node, 0.0) + elapsed

                    # ---------- 节点开始：摘要 / 补全 / 检索 / 评估 / 重写 / 生成 ----------
                    if kind == "on_chain_start" and node in _NODE_NAMES:
                        if event_name != node:
                            continue

                        if node == REWRITE_NODE:
                            rewrite_attempt += 1
                            message = (
                                f"评估不相关，正在进行第 {rewrite_attempt} 次重试，"
                                "并优化检索查询…"
                            )
                        else:
                            message = NODE_START_STATUS[node]

                        yield ("status", {"node": node, "message": message})

                    # ---------- 评估结束：告知评估结论 ----------
                    elif kind == "on_chain_end" and node == "evaluate":
                        if event_name != node:
                            continue

                        output = (event.get("data") or {}).get("output")
                        verdict = (
                            output.get("is_relevant")
                            if isinstance(output, dict)
                            else None
                        )
                        if verdict == "YES":
                            yield (
                                "status",
                                {
                                    "node": "evaluate",
                                    "message": "检索结果与问题相关，准备生成答案…",
                                },
                            )
                        elif verdict == "NO":
                            yield (
                                "status",
                                {
                                    "node": "evaluate",
                                    "message": "未找到足够相关的资料",
                                },
                            )

                    # ---------- 生成阶段 token 增量 ----------
                    elif kind == "on_chat_model_stream" and node == "generate":
                        text = _extract_text(
                            (event.get("data") or {}).get("chunk")
                        )
                        if text:
                            if not answer_started:
                                first_answer_ms = round((time.perf_counter() - started) * 1000, 1)
                            answer_started = True
                            yield ("answer", {"delta": text})

                    # ---------- 兜底：模型未产生流式 token 时一次性推送 ----------
                    elif (
                        kind == "on_chat_model_end"
                        and node == "generate"
                        and not answer_started
                    ):
                        text = _extract_text(
                            (event.get("data") or {}).get("output")
                        )
                        if text:
                            first_answer_ms = round((time.perf_counter() - started) * 1000, 1)
                            answer_started = True
                            yield ("answer", {"delta": text})

                    # ---------- 兜底：生成节点未调用模型（如直接拒答） ----------
                    elif (
                        kind == "on_chain_end"
                        and node == "generate"
                        and event_name == "generate"
                        and not answer_started
                    ):
                        output = (event.get("data") or {}).get("output")
                        messages_out = (
                            output.get("messages")
                            if isinstance(output, dict)
                            else None
                        )
                        if messages_out:
                            text = _extract_text(messages_out[-1])
                            if text:
                                first_answer_ms = round((time.perf_counter() - started) * 1000, 1)
                                answer_started = True
                                yield ("answer", {"delta": text})
        except (TimeoutError, APITimeoutError):
            interrupted_node = next(reversed(node_starts), None)
            if interrupted_node:
                elapsed = (time.perf_counter() - node_starts[interrupted_node]) * 1000
                node_times[interrupted_node] = node_times.get(interrupted_node, 0.0) + elapsed
            logger.warning(
                "对话超时：thread_id=%s, node=%s, elapsed=%.2fs, answer_started=%s",
                thread_id, interrupted_node, time.perf_counter() - started, answer_started,
            )
            values = await _safe_state_values(graph, config)
            # 超时可能早于本轮首次落盘。不能把上一轮的资料当作本轮节选返回。
            if initial_state.get("turn_id") != values.get("turn_id"):
                values = {}
            if answer_started:
                yield ("answer", {"delta": TIMEOUT_PARTIAL_NOTICE})
            else:
                # 改写中和二次检索中，检查点仍可能指向本轮已经判为 NO 的旧候选。
                contexts = values.get("parent_contexts") or []
                if interrupted_node not in (None, "evaluate", "generate"):
                    contexts = []
                sources = align_sources(
                    contexts, values.get("sub_chunks") or [], initial_state["dept_id"]
                )
                first_answer_ms = round((time.perf_counter() - started) * 1000, 1)
                yield ("answer", {"delta": build_timeout_degraded_answer(contexts, sources)})
            yield ("done", finish(values, timed_out=True))
            return

        # 兼容不提供根输出的事件实现。回读时也必须验证本轮归属。
        if final_values is None:
            snapshot = await graph.aget_state(config)
            final_values = snapshot.values or {}
            if (final_values.get("turn_id") != initial_state["turn_id"]
                    or final_values.get("dept_id") != initial_state["dept_id"]):
                raise RuntimeError("会话检查点与本轮请求不匹配")
        values = final_values
        verdict = values.get("is_relevant", "NO")

        if verdict == "NO" and not answer_started:
            # 重试耗尽时图会进入 abstain 节点；这里把固定拒答文案作为 answer 推送，
            # 避免前端只收到状态、却看不到任何回答。
            abstain_text = _last_ai_text(values.get("messages") or [])
            if abstain_text:
                first_answer_ms = round((time.perf_counter() - started) * 1000, 1)
                answer_started = True
                yield ("answer", {"delta": abstain_text})
            else:
                yield (
                    "status",
                    {
                        "node": "end",
                        "message": "重试次数已耗尽，未能找到相关资料",
                    },
                )

        yield ("done", finish(values, timed_out=False))

    except RetrievalUnavailable:
        logger.warning("检索服务不可用，未能取得候选")
        yield ("error", {"message": "知识库检索暂时不可用，请稍后重试", "code": "retrieval_unavailable"})
    except asyncio.CancelledError:
        # 客户端主动断开连接，属于正常结束，不记录为异常
        logger.info("客户端已断开，终止本轮 Agent 执行")
        raise
    except Exception:
        logger.exception("Agent 执行失败")
        yield ("error", {"message": "服务处理失败，请稍后重试"})


def build_timeout_degraded_answer(
    parent_contexts: Any, sources: list[dict[str, Any]] | None = None,
) -> str:
    """超时只展示待核对的父块节选。文件名和页码来自当前轮检索元数据。"""
    if not isinstance(parent_contexts, (list, tuple)):
        return TIMEOUT_FALLBACK_MESSAGE

    excerpts: list[str] = []
    for index, context in enumerate(parent_contexts):
        if not isinstance(context, str) or not context.strip():
            continue
        text = context.strip()
        if len(text) > TIMEOUT_EXCERPT_BLOCK_CHARS:
            text = text[:TIMEOUT_EXCERPT_BLOCK_CHARS].rstrip() + "…"
        source = sources[index] if sources and index < len(sources) else {}
        label = source_label(source)
        if label:
            start, end = source.get("parent_page_start"), source.get("parent_page_end")
            if type(start) is int and type(end) is int and 1 <= start <= end:
                label += f" · 第 {start if start == end else f'{start}–{end}'} 页"
            text = f"{label}\n{text}"
        excerpts.append(f"[{len(excerpts) + 1}] {text}")
        if len(excerpts) >= TIMEOUT_EXCERPT_MAX_BLOCKS:
            break

    if not excerpts:
        return TIMEOUT_FALLBACK_MESSAGE
    return TIMEOUT_DEGRADED_PREFIX + "\n\n".join(excerpts)


def count_conversation_chars(messages: Any) -> int:
    """统计会话中所有用户提问与助手回答的原始字符数。"""
    if not isinstance(messages, (list, tuple)):
        return 0
    total = 0
    for message in messages:
        if isinstance(message, (HumanMessage, AIMessage)):
            total += len(_extract_text(message))
    return total


def _build_done_payload(
    config: dict[str, Any],
    initial_state: AgentState,
    values: dict[str, Any],
    rewrite_attempt: int,
    *,
    timed_out: bool,
) -> dict[str, Any]:
    """构造 done 事件载荷（正常结束与超时降级共用）。"""
    report = {} if timed_out else values.get("citation_report") or {}
    return {
        "thread_id": config["configurable"]["thread_id"],
        "dept_id": values.get("dept_id", initial_state["dept_id"]),
        "is_relevant": values.get("is_relevant", "NO"),
        "retry_count": values.get("retry_count", rewrite_attempt),
        "query_condensed": bool(values.get("query_condensed", False)),
        # 上下文用量观测信息（仅保留块数与 Token/字符统计，不做 Token 裁剪）
        "context_usage": values.get("context_usage") or {},
        "history_summarized_turns": int(
            values.get("history_summarized_turns") or 0
        ),
        "timed_out": timed_out,
        "citations": report.get("citations", []),
        "invalid_citations": report.get("invalid_citations", []),
        "citation_status": report.get("citation_status", "none"),
        "retrieval_runs": values.get("retrieval_runs") or [],
        "repeated_query": bool(values.get("repeated_query")),
    }


async def _safe_state_values(
    graph: CompiledStateGraph,
    config: dict[str, Any],
) -> dict[str, Any]:
    """超时后尽力读取最新检查点状态；读取失败不影响降级回答。"""
    try:
        snapshot = await graph.aget_state(config)
        return dict(snapshot.values or {})
    except Exception:  # noqa: BLE001 - 降级路径不能再次失败
        logger.warning("超时后读取检查点状态失败", exc_info=True)
        return {}


def _last_ai_text(messages: Any) -> str:
    """从消息列表中取最后一条 AIMessage 的文本。"""
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return _extract_text(message).strip()
    return ""


def _extract_text(message: Any) -> str:
    """从 BaseMessage / AIMessageChunk 中提取纯文本。

    兼容字符串内容与多模态内容块（``[{"type": "text", "text": ...}]``）。
    """
    if message is None:
        return ""

    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)

    return str(content) if content is not None else ""
