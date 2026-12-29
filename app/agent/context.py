"""上下文治理：父块去重与用量统计。

职责：
- 对检索命中的父块去重并保持相关性顺序；
- 统计提示词、问题、上下文资料的 Token / 字符用量，供日志与 SSE ``context_usage`` 观测；
- 上下文窗口不再按 Token 预算裁剪：检索到的父块全部进入评估与生成，
  会话累计长度由 API 入口的 ``CONVERSATION_MAX_CHARS`` 控制。

说明：
- Token 计数优先使用 ``tiktoken``；在离线、缓存缺失等场景下自动降级为
  字符启发式估算（中文按字、其他字符按 4 字符 1 token），仅影响观测数值；
- tiktoken 首次加载编码器可能下载词典。无缓存的离线测试可直接使用字符估算。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Iterable

logger = logging.getLogger(__name__)

# tiktoken 的编码器只在首次使用时加载，之后进程内复用
_encoder: Any = None
_encoder_loaded = False


def warm_up_tokenizer() -> bool:
    """预加载分词器。

    ``tiktoken`` 首次加载可能需要下载词典（耗时可达数十秒），
    在服务启动阶段预热，避免让第一个提问的用户承担这段延迟。

    Returns:
        ``True`` 表示 tiktoken 可用；``False`` 表示已降级为启发式估算。
    """
    return _get_encoder() is not None


def count_tokens(text: str) -> int:
    """估算文本的 Token 数。

    Args:
        text: 待估算的文本；``None`` 或空串返回 0。

    Returns:
        Token 数量，至少为 0。
    """
    if not text:
        return 0

    encoder = _get_encoder()
    if encoder is not None:
        try:
            return len(encoder.encode(text))
        except Exception:
            # 极端情况下（超长文本、编码器异常）继续走启发式估算
            logger.warning("tiktoken 计数失败，改用启发式估算", exc_info=True)

    return _estimate_tokens(text)


@dataclass(frozen=True)
class ContextSelection:
    """一次上下文整理的结果（仅观测，不做预算裁剪）。"""

    contexts: tuple[str, ...]
    prompt_tokens: int
    question_tokens: int
    context_tokens: int
    char_count: int
    kept_blocks: int

    def as_dict(self) -> dict[str, Any]:
        """转为可直接写入状态 / SSE 事件的字典。"""
        return {
            "prompt_tokens": self.prompt_tokens,
            "question_tokens": self.question_tokens,
            "context_tokens": self.context_tokens,
            "char_count": self.char_count,
            "kept_blocks": self.kept_blocks,
        }


def select_parent_contexts(
    parent_contexts: Iterable[str],
    *,
    system_prompt: str,
    question: str,
) -> ContextSelection:
    """整理进入评估与生成的父块上下文。

    上下文窗口不再设 Token 上限：去重后按传入顺序（相关性从高到低）
    全部保留，供相关性判断、答案生成和评测共用。

    Args:
        parent_contexts: 去重前的父块文本，顺序应保持相关性从高到低。
        system_prompt: 本轮使用的系统提示。
        question: 本轮用于评估/生成的问题文本。

    Returns:
        :class:`ContextSelection`，其中 ``contexts`` 为全部去重后的父块。
    """
    candidates = _dedupe(parent_contexts)
    context_text = "\n\n".join(candidates)
    selection = ContextSelection(
        contexts=tuple(candidates),
        prompt_tokens=count_tokens(system_prompt),
        question_tokens=count_tokens(question),
        context_tokens=count_tokens(context_text),
        char_count=len(context_text),
        kept_blocks=len(candidates),
    )
    logger.info(
        "上下文整理完成：保留=%d 块, 资料 Token=%d, 字符数=%d（Token 不做上限裁剪）",
        selection.kept_blocks,
        selection.context_tokens,
        selection.char_count,
    )
    return selection


# =====================================================================
# 内部工具函数
# =====================================================================
def _get_encoder() -> Any:
    """惰性加载 tiktoken 编码器；失败后本进程不再重试。"""
    global _encoder, _encoder_loaded

    if _encoder_loaded:
        return _encoder

    _encoder_loaded = True
    try:
        import tiktoken

        _encoder = tiktoken.get_encoding("cl100k_base")
        logger.info("上下文治理：tiktoken(cl100k_base) 分词器已就绪")
    except Exception as exc:  # noqa: BLE001 - 任何失败都应降级而不是中断服务
        _encoder = None
        logger.warning(
            "上下文治理：tiktoken 不可用，降级为字符启发式估算（%s: %s）",
            type(exc).__name__,
            exc,
        )
    return _encoder


def _estimate_tokens(text: str) -> int:
    """无 tiktoken 时的保守估算：中文按字，其余按 4 字符 1 token。"""
    cjk = 0
    other = 0
    for char in text:
        code = ord(char)
        if (
            0x4E00 <= code <= 0x9FFF  # 常用汉字
            or 0x3400 <= code <= 0x4DBF  # 扩展 A
            or 0xF900 <= code <= 0xFAFF  # 兼容汉字
        ):
            cjk += 1
        else:
            other += 1
    return cjk + math.ceil(other / 4)


def _dedupe(contexts: Iterable[str]) -> list[str]:
    """去重并保持顺序，防御上游重复传入同一父块。"""
    seen: set[str] = set()
    result: list[str] = []
    for text in contexts:
        if not isinstance(text, str):
            continue
        normalized = text.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result
