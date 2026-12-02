"""上下文治理自检：预算分配、整块裁剪、零证据拒答与追问补全降级。

不依赖云端模型与 Qdrant，可在任意环境执行：
    .venv\\Scripts\\python.exe scripts\\context_smoke.py

覆盖场景：
1. 预算内按相关性逐块放入，父块不被截断；
2. 超大块整块跳过后，继续尝试后面的短块；
3. 预算为 0 时返回空上下文；
4. 指代 / 续问触发补全，自足问题不触发；
5. 历史收集排除当前问题；
6. 生成 Prompt 带裁剪提示且保留完整父块；
7. 预算不足时生成节点直接拒答，不调用模型；
8. 补全失败时回退原始问题。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from app.agent import nodes  # noqa: E402
from app.agent.context import (  # noqa: E402
    CONTEXT_BUDGET_REFUSAL,
    TRUNCATION_NOTICE_TEMPLATE,
    count_tokens,
    select_parent_contexts,
    warm_up_tokenizer,
)
from app.config import settings  # noqa: E402

# 裁剪提示的 Token 开销在预算里是固定预留的，测试构造预算时需要一并计入
NOTICE = TRUNCATION_NOTICE_TEMPLATE.format(kept=99, dropped=99)

checks = 0


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def check(condition: bool, message: str) -> None:
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)


def test_budget_selection() -> None:
    """预算内逐块放入，超出预算的块整块丢弃。"""
    blocks = ["甲" * 20, "乙" * 20, "丙" * 20]
    per_block = count_tokens(blocks[0])
    max_input = (
        count_tokens("系统提示")
        + count_tokens("问题")
        + 100
        + 10
        + count_tokens(NOTICE)
        + per_block
    )

    selection = select_parent_contexts(
        blocks,
        system_prompt="系统提示",
        question="问题",
        max_input_tokens=max_input,
        output_reserve_tokens=100,
        safety_margin_tokens=10,
    )
    check(selection.kept_blocks == 1, f"应只保留 1 块，实际 {selection.kept_blocks}")
    check(selection.contexts == (blocks[0],), "应保留第一块且内容不变")
    check(selection.dropped_blocks == 2, "应裁剪 2 块")
    check(selection.truncated is True, "应标记为已裁剪")
    check(
        all(len(ctx) == len(blocks[0]) for ctx in selection.contexts),
        "父块被截断了",
    )


def test_oversized_block_skipped() -> None:
    """超大块被跳过，后面的短块仍可放入。"""
    huge = "巨" * 5000
    small = "小" * 10
    max_input = (
        count_tokens("系统提示")
        + count_tokens("问题")
        + 100
        + 10
        + count_tokens(NOTICE)
        + count_tokens(small)
    )

    selection = select_parent_contexts(
        [huge, small],
        system_prompt="系统提示",
        question="问题",
        max_input_tokens=max_input,
        output_reserve_tokens=100,
        safety_margin_tokens=10,
    )
    check(selection.contexts == (small,), "超大块跳过后应继续放入短块")
    check(selection.oversized_blocks == 1, "应统计到 1 个超预算块")
    check(selection.dropped_blocks == 1, "应裁剪 1 块")


def test_zero_budget() -> None:
    """预算为 0 时一块都不放。"""
    selection = select_parent_contexts(
        ["任意内容"],
        system_prompt="系统提示",
        question="问题",
        max_input_tokens=100,
        output_reserve_tokens=100,
        safety_margin_tokens=10,
    )
    check(selection.contexts == (), "预算不足时应返回空上下文")
    check(selection.budget_tokens == 0, "剩余预算应为 0")


def test_condensation_heuristics() -> None:
    """指代 / 续问触发补全，自足问题不触发。"""
    check(nodes._needs_condensation("那病假呢？") is True, "续问应触发补全")
    check(nodes._needs_condensation("这个政策适用于谁？") is True, "指代应触发补全")
    check(
        nodes._needs_condensation("入职满一年的员工每年有多少天年假？") is False,
        "自足问题不应触发补全",
    )
    check(nodes._needs_condensation("年假有几天？") is False, "普通问题不应触发补全")


def test_history_collection() -> None:
    """历史收集应包含前几轮，并排除当前问题。"""
    history = nodes._collect_history(
        [
            HumanMessage(content="年假有几天？"),
            AIMessage(content="入职满一年有 10 天年假。"),
            HumanMessage(content="那病假呢？"),
        ],
        question="那病假呢？",
        max_turns=3,
        max_chars=1500,
    )
    check("年假有几天" in history, f"历史缺少上一轮问题：{history}")
    check("入职满一年有 10 天年假" in history, f"历史缺少上一轮回答：{history}")
    check("那病假呢" not in history, f"历史不应包含当前问题：{history}")


def test_generate_prompt_notice() -> None:
    """裁剪提示存在，父块内容完整。"""
    messages = nodes.build_generate_messages(
        "问题", ["第一段", "第二段"], truncated=True, dropped_blocks=3
    )
    human_text = messages[-1].content
    check("已按相关性选取 2 段" in human_text, f"缺少裁剪提示：{human_text}")
    check("第一段" in human_text and "第二段" in human_text, "父块内容缺失")


def test_generate_refuses_without_model() -> None:
    """预算不足时直接拒答，不调用模型。"""
    with patch.object(
        settings,
        "context_max_input_tokens",
        settings.llm_max_tokens + 200,
    ), patch.object(nodes, "get_llm", side_effect=AssertionError("不应调用模型")):
        result = asyncio.run(
            nodes.generate_node(
                {
                    "question": "问题",
                    "parent_contexts": ["很长的资料" * 100],
                    "dept_id": "context_smoke",
                }
            )
        )
    check(
        result["messages"][0].content == CONTEXT_BUDGET_REFUSAL,
        "预算不足应返回统一拒答",
    )
    check(result["context_usage"]["refused"] is True, "应标记 refused=True")


def test_condense_falls_back() -> None:
    """模型不可用时回退原始问题。"""
    with patch.object(nodes, "get_llm", side_effect=RuntimeError("模型不可用")):
        result = asyncio.run(
            nodes.condense_node(
                {
                    "question": "那病假呢？",
                    "dept_id": "context_smoke",
                    "messages": [
                        HumanMessage(content="年假有几天？"),
                        AIMessage(content="10 天。"),
                        HumanMessage(content="那病假呢？"),
                    ],
                }
            )
        )
    check(result["retrieval_query"] == "那病假呢？", "补全失败应回退原问题")
    check(result["query_condensed"] is False, "补全失败不应标记已改写")


def main() -> int:
    _configure_stdout()
    check(warm_up_tokenizer(), "分词器未就绪")
    check(count_tokens("") == 0, "空文本 Token 应为 0")
    check(count_tokens("年假") >= 1, "中文 Token 计数异常")

    test_budget_selection()
    test_oversized_block_skipped()
    test_zero_budget()
    test_condensation_heuristics()
    test_history_collection()
    test_generate_prompt_notice()
    test_generate_refuses_without_model()
    test_condense_falls_back()

    print(f"上下文治理自检通过：{checks} 项断言")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"\n自检失败：{exc}", file=sys.stderr)
        sys.exit(1)
