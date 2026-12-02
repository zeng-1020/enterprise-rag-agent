"""LangGraph 执行事件 → 应用层事件流。

``/api/chat`` 通过本模块消费图执行事件；后续如需新增其他协议出口
（例如工作流平台、消息网关），可直接复用同一份事件流：
只有“如何封装”不同，没有任何一份 RAG 逻辑被复制。

产出的事件均为 ``(event, payload)`` 二元组：

- ``("status", {"node": ..., "message": ...})``：内部流程状态
- ``("answer", {"delta": ...})``：大模型输出增量
- ``("done", {...})``：本轮结束，携带 thread_id / 相关性 / 重试次数等
- ``("error", {"message": ...})``：服务端异常（仅在流已经开始后出现）

注意：``error`` 之后不会再产出 ``done``，与历史 ``/api/chat`` 行为一致。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph

from app.agent.state import AgentState

logger = logging.getLogger(__name__)

# 节点开始时的状态提示
NODE_START_STATUS = {
    "condense": "正在结合对话上下文理解问题…",
    "retrieve": "正在检索知识库…",
    "evaluate": "正在评估检索结果的相关性…",
    "generate": "正在生成答案…",
    "abstain": "未找到足够相关资料，正在返回兜底说明…",
}

# rewrite 节点带重试序号，单独处理
REWRITE_NODE = "rewrite"

_NODE_NAMES = {"condense", "retrieve", "evaluate", "rewrite", "generate", "abstain"}

__all__ = ["NODE_START_STATUS", "REWRITE_NODE", "stream_agent_events"]


async def stream_agent_events(
    graph: CompiledStateGraph,
    initial_state: AgentState,
    config: dict[str, Any],
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """消费 ``graph.astream_events``，转换为应用层事件。

    Args:
        graph: lifespan 托管的已编译 Agent 图。
        initial_state: 单轮初始状态，见 :func:`app.agent.state.create_initial_state`。
        config: 运行配置，必须包含 ``configurable.thread_id``。

    Yields:
        ``(event, payload)`` 元组，event 取值 ``status`` / ``answer`` /
        ``done`` / ``error``。
    """
    answer_started = False
    rewrite_attempt = 0

    try:
        yield (
            "status",
            {"node": "start", "message": "已连接，正在处理问题…"},
        )

        async for event in graph.astream_events(
            initial_state,
            config=config,
            version="v2",
        ):
            kind = event.get("event")
            metadata = event.get("metadata") or {}
            node = metadata.get("langgraph_node")
            event_name = event.get("name")

            # ---------- 节点开始：补全 / 检索 / 评估 / 重写 / 生成 ----------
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
                    output.get("is_relevant") if isinstance(output, dict) else None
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
                text = _extract_text((event.get("data") or {}).get("chunk"))
                if text:
                    answer_started = True
                    yield ("answer", {"delta": text})

            # ---------- 兜底：模型未产生流式 token 时一次性推送 ----------
            elif (
                kind == "on_chat_model_end"
                and node == "generate"
                and not answer_started
            ):
                text = _extract_text((event.get("data") or {}).get("output"))
                if text:
                    answer_started = True
                    yield ("answer", {"delta": text})

            # ---------- 兜底：生成节点未调用模型（如预算不足直接拒答） ----------
            elif (
                kind == "on_chain_end"
                and node == "generate"
                and event_name == "generate"
                and not answer_started
            ):
                output = (event.get("data") or {}).get("output")
                messages_out = (
                    output.get("messages") if isinstance(output, dict) else None
                )
                if messages_out:
                    text = _extract_text(messages_out[-1])
                    if text:
                        answer_started = True
                        yield ("answer", {"delta": text})

        # 图执行完成后读取最终状态（连接由 lifespan 托管，仍在同一事件循环内）
        snapshot = await graph.aget_state(config)
        values = snapshot.values or {}
        verdict = values.get("is_relevant", "NO")
        retry_count = values.get("retry_count", rewrite_attempt)

        if verdict == "NO" and not answer_started:
            # 重试耗尽时图会进入 abstain 节点；这里把固定拒答文案作为 answer 推送，
            # 避免前端只收到状态、却看不到任何回答。
            abstain_text = _last_ai_text(values.get("messages") or [])
            if abstain_text:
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

        yield (
            "done",
            {
                "thread_id": config["configurable"]["thread_id"],
                "dept_id": values.get("dept_id", initial_state["dept_id"]),
                "is_relevant": verdict,
                "retry_count": retry_count,
                # 上下文治理的可观测信息，供前端/日志排查
                "query_condensed": bool(values.get("query_condensed", False)),
                "context_usage": values.get("context_usage") or {},
            },
        )

    except asyncio.CancelledError:
        # 客户端主动断开连接，属于正常结束，不记录为异常
        logger.info("客户端已断开，终止本轮 Agent 执行")
        raise
    except Exception:
        logger.exception("Agent 执行失败")
        yield ("error", {"message": "服务处理失败，请稍后重试"})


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
