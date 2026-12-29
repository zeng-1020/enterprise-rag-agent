"""多轮对话历史整理：原始轮次拆分、最近轮次提取与滚动摘要辅助。

约定：
- “一轮”= 一次用户提问 + 对应的助手回答；
- 最近 ``max_turns`` 轮保留原文，更早的轮次交给摘要节点压缩；
- 当前正在处理的问题不计入历史轮次。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass(frozen=True)
class ConversationTurn:
    """一轮已发生的对话。"""

    user: str
    assistant: str = ""


def content_to_text(content: Any) -> str:
    """兼容字符串与多模态内容块的消息文本提取。"""
    if content is None:
        return ""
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
    return str(content)


def split_completed_turns(
    messages: Iterable[BaseMessage],
    *,
    question: str,
) -> list[ConversationTurn]:
    """把当前问题之前的历史消息拆分为轮次列表。

    排除当前问题本身；系统消息、工具消息不参与历史轮次。
    若上一轮因超时/异常没有助手回答，仍保留该轮的提问文本。
    """
    prior = _exclude_current_question(list(messages), question)
    turns: list[ConversationTurn] = []
    current_user: str | None = None
    assistant_parts: list[str] = []

    def flush() -> None:
        nonlocal current_user, assistant_parts
        if current_user is not None:
            turns.append(
                ConversationTurn(
                    user=current_user,
                    assistant="\n".join(assistant_parts).strip(),
                )
            )
        current_user = None
        assistant_parts = []

    for message in prior:
        text = content_to_text(getattr(message, "content", "")).strip()
        if isinstance(message, HumanMessage):
            flush()
            current_user = text
        elif isinstance(message, AIMessage):
            if current_user is None:
                continue
            if text:
                assistant_parts.append(text)

    flush()
    return turns


def render_turn(turn: ConversationTurn) -> str:
    """把一轮对话渲染为提示词文本。"""
    if turn.assistant:
        return f"用户：{turn.user}\n助手：{turn.assistant}"
    return f"用户：{turn.user}"


def render_turns(turns: Iterable[ConversationTurn]) -> str:
    """把多轮对话渲染为提示词文本（由旧到新）。"""
    return "\n\n".join(render_turn(turn) for turn in turns)


def collect_recent_history(
    messages: Iterable[BaseMessage],
    *,
    question: str,
    max_turns: int,
) -> str:
    """提取当前问题之前最近 ``max_turns`` 轮对话原文。"""
    if max_turns <= 0:
        return ""
    turns = split_completed_turns(messages, question=question)
    return render_turns(turns[-max_turns:])


# 摘要输出清理：去掉模型偶尔带出的前缀/引号/代码围栏
_SUMMARY_PREFIX = re.compile(
    r"^(?:对话)?(?:摘要|总结|summary)\s*[:：]\s*",
    flags=re.IGNORECASE,
)


def clean_summary(text: str, max_chars: int) -> str:
    """清理摘要模型输出并限制最大字符数。"""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    cleaned = _SUMMARY_PREFIX.sub("", cleaned).strip()
    cleaned = cleaned.strip("\"'“”‘’").strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "…"
    return cleaned


def _exclude_current_question(
    messages: list[BaseMessage], question: str
) -> list[BaseMessage]:
    """从消息列表末尾排除当前问题。"""
    if not messages:
        return []
    target = (question or "").strip()
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, HumanMessage):
            continue
        text = content_to_text(message.content).strip()
        if text == target:
            return messages[:index]
        # 末尾连续出现非当前问题的人类消息时，不再向前误删更早的同文问题
        if index == len(messages) - 1 or all(
            not isinstance(item, HumanMessage) for item in messages[index + 1 :]
        ):
            break
    if messages and isinstance(messages[-1], HumanMessage):
        return messages[:-1]
    return messages
