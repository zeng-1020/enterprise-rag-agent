"""上下文治理：Token 预算分配与整块裁剪。

职责：
- 在检索结果进入生成之前，按固定预算决定“这一轮能放哪些父块”；
- 整块取舍，绝不从父块中间截断，避免句子被切断后语义漂移；
- 提供可观测的用量信息，便于日志、SSE 事件和前端展示。

预算顺序（从先到后）：
1. 系统提示；
2. 当前问题；
3. 输出预留（取 ``LLM_MAX_TOKENS``，为模型回答留出空间）；
4. 安全余量（吸收分词差异与消息模板开销）；
5. 检索资料（剩余空间，按相关性逐块放入）。

说明：
- Token 计数优先使用 ``tiktoken``；在离线、缓存缺失等场景下自动降级为
  字符启发式估算（中文按字、其他字符按 4 字符 1 token），保证功能可用；
- 本模块是纯函数，不发起网络请求，便于单测与在任意调用链中复用。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Iterable

logger = logging.getLogger(__name__)

# 裁剪提示：放在参考资料开头，让模型知道上下文是节选
TRUNCATION_NOTICE_TEMPLATE = (
    "（资料较多，已按相关性选取 {kept} 段，另有 {dropped} 段未放入上下文；"
    "若信息不足请明确说明。）"
)

# 预算不足、一块资料都放不下时的统一拒答文案
CONTEXT_BUDGET_REFUSAL = (
    "根据现有资料无法回答：检索到的内容过长，超出本轮可用的上下文预算。"
    "请把问题问得更具体一些，或缩小要查询的主题范围。"
)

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
    """一次上下文预算分配的结果。"""

    contexts: tuple[str, ...]
    prompt_tokens: int
    question_tokens: int
    output_reserve_tokens: int
    safety_margin_tokens: int
    budget_tokens: int
    used_tokens: int
    kept_blocks: int
    dropped_blocks: int
    oversized_blocks: int
    truncated: bool

    @property
    def usage_ratio(self) -> float:
        """检索预算的使用比例，保留 4 位小数，便于日志展示。"""
        if self.budget_tokens <= 0:
            return 0.0
        return round(self.used_tokens / self.budget_tokens, 4)

    def as_dict(self) -> dict[str, Any]:
        """转为可直接写入状态 / SSE 事件的字典。"""
        return {
            "prompt_tokens": self.prompt_tokens,
            "question_tokens": self.question_tokens,
            "output_reserve_tokens": self.output_reserve_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "budget_tokens": self.budget_tokens,
            "used_tokens": self.used_tokens,
            "usage_ratio": self.usage_ratio,
            "kept_blocks": self.kept_blocks,
            "dropped_blocks": self.dropped_blocks,
            "oversized_blocks": self.oversized_blocks,
            "truncated": self.truncated,
        }


def select_parent_contexts(
    parent_contexts: Iterable[str],
    *,
    system_prompt: str,
    question: str,
    max_input_tokens: int,
    output_reserve_tokens: int,
    safety_margin_tokens: int = 64,
) -> ContextSelection:
    """在输入 Token 预算内挑选父块。

    策略：
    1. 先扣除系统提示、当前问题、输出预留、安全余量和裁剪提示的开销；
    2. 剩余空间按传入顺序（检索相关性从高到低）逐块尝试；
    3. 放不下的块整块跳过，继续尝试后面的块——后面的块更短时仍可能放下；
    4. 单个父块就超过全部检索预算的，单独计数，便于排查切块过大问题。

    Args:
        parent_contexts: 去重后的父块文本，顺序应保持相关性从高到低。
        system_prompt: 生成阶段使用的系统提示。
        question: 用户当前问题。
        max_input_tokens: 本轮输入预算上限。
        output_reserve_tokens: 为模型输出预留的 Token 数。
        safety_margin_tokens: 额外安全余量。

    Returns:
        :class:`ContextSelection`，其中 ``contexts`` 为最终进入提示的父块。

    Raises:
        ValueError: ``max_input_tokens`` 或 ``output_reserve_tokens`` 非法。
    """
    if not isinstance(max_input_tokens, int) or max_input_tokens <= 0:
        raise ValueError("max_input_tokens 必须是正整数")
    if not isinstance(output_reserve_tokens, int) or output_reserve_tokens < 0:
        raise ValueError("output_reserve_tokens 必须是非负整数")
    if not isinstance(safety_margin_tokens, int) or safety_margin_tokens < 0:
        raise ValueError("safety_margin_tokens 必须是非负整数")

    candidates = _dedupe(parent_contexts)
    prompt_tokens = count_tokens(system_prompt)
    question_tokens = count_tokens(question)
    # 裁剪提示按最坏情况预留，避免放完资料后没有空间写提示
    notice_tokens = count_tokens(
        TRUNCATION_NOTICE_TEMPLATE.format(kept=99, dropped=99)
    )
    fixed_tokens = (
        prompt_tokens
        + question_tokens
        + output_reserve_tokens
        + safety_margin_tokens
        + notice_tokens
    )
    budget_tokens = max(0, max_input_tokens - fixed_tokens)
    remaining = budget_tokens

    kept: list[str] = []
    dropped_blocks = 0
    oversized_blocks = 0

    for text in candidates:
        block_tokens = count_tokens(text)
        if block_tokens <= 0:
            continue

        if block_tokens > remaining:
            dropped_blocks += 1
            if block_tokens > budget_tokens:
                oversized_blocks += 1
            logger.debug(
                "上下文预算不足，整块跳过：需要 %d，剩余 %d", block_tokens, remaining
            )
            continue

        kept.append(text)
        remaining -= block_tokens

    used_tokens = budget_tokens - remaining
    selection = ContextSelection(
        contexts=tuple(kept),
        prompt_tokens=prompt_tokens,
        question_tokens=question_tokens,
        output_reserve_tokens=output_reserve_tokens,
        safety_margin_tokens=safety_margin_tokens,
        budget_tokens=budget_tokens,
        used_tokens=used_tokens,
        kept_blocks=len(kept),
        dropped_blocks=dropped_blocks,
        oversized_blocks=oversized_blocks,
        truncated=dropped_blocks > 0,
    )

    logger.info(
        "上下文预算分配完成：预算=%d, 使用=%d, 保留=%d 块, 裁剪=%d 块, 超预算块=%d",
        budget_tokens,
        used_tokens,
        len(kept),
        dropped_blocks,
        oversized_blocks,
    )
    return selection


def build_truncation_notice(kept_blocks: int, dropped_blocks: int) -> str:
    """生成放在参考资料前的裁剪提示。"""
    return TRUNCATION_NOTICE_TEMPLATE.format(
        kept=kept_blocks, dropped=dropped_blocks
    )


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
        if (
            "一" <= char <= "鿿"  # 常用汉字
            or "㐀" <= char <= "䶿"  # 扩展 A
            or "豈" <= char <= "﫿"  # 兼容汉字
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
