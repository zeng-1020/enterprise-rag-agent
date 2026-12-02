"""RAG 答案生成与幻觉率评测。

流程：
1. 读取 JSONL 评测集；
2. 用生产 Agent 图（condense / retrieve / evaluate / rewrite / generate）生成答案；
3. 用 LLM 裁判对照标准答案与生成时使用的上下文，评估：
   - answer_correct：答案是否正确
   - supported_claims / unsupported_claims：有依据 / 无依据的陈述数
   - faithfulness：有依据陈述 / 总陈述
   - refused：是否明确拒答
4. 汇总答案准确率、幻觉率、拒答率和按题型统计。

用法：
    .venv\\Scripts\\python.exe scripts\\eval_answers.py --dataset data\\召回测试集_困难版.jsonl
    .venv\\Scripts\\python.exe scripts\\eval_answers.py --dataset ... --limit 3

注意：
- 该脚本会调用 LLM、Embedding、Qdrant 和 Rerank，产生真实 API 费用；
- 多轮题使用同一 thread_id 依次执行；
- 评测集放在 data/ 下时不会提交 Git；
- LLM 裁判是辅助评估，重要结论仍应人工抽检。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost,::1")
os.environ.setdefault("no_proxy", os.environ["NO_PROXY"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage  # noqa: E402

from app.agent.context import select_parent_contexts  # noqa: E402
from app.agent.graph import (  # noqa: E402
    agent_graph_lifespan,
    build_thread_config,
)
from app.agent.nodes import (  # noqa: E402
    _dept_display_name,
    _render_generate_system_prompt,
)
from app.agent.state import create_initial_state  # noqa: E402
from app.config import settings  # noqa: E402
from app.core.llm import get_llm  # noqa: E402

DEFAULT_DATASET = PROJECT_ROOT / "data" / "召回测试集_困难版.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eval_reports"

JUDGE_SYSTEM_PROMPT = """你是严格的 RAG 答案评审员。
你会收到：用户问题、标准答案、检索上下文、系统回答、该题是否可回答。

请按以下规则评估：
1. 把系统回答拆成可验证的事实陈述；忽略“依据：”后面的引用列表本身。
2. 判断每条事实陈述是否能被检索上下文直接支持：
   - 上下文中有明确依据：计入 supported_claims；
   - 上下文中没有依据，或与上下文矛盾：计入 unsupported_claims。
3. 如果系统回答明确表示“根据现有资料无法回答”“资料不足”等，则 refused=true；
   拒答本身不视为幻觉。
4. answer_correct：
   - 可回答题：回答是否包含标准答案的核心事实；
   - 不可回答题：回答是否明确拒答或说明知识库没有相关信息。
5. 不要因为回答没有逐字复述标准答案就判错，抓住关键事实即可。

只输出一个 JSON 对象，不要输出 Markdown 代码围栏、解释或其它文字。格式：
{
  "supported_claims": 0,
  "unsupported_claims": 0,
  "answer_correct": false,
  "refused": false,
  "reason": "一句话说明"
}
"""


def load_items(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_no} 行不是合法 JSON：{exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"第 {line_no} 行不是 JSON 对象")
        items.append(item)
    return items


def content_text(content: Any) -> str:
    """把 LangChain message content 转成纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content or "")


def last_ai_answer(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return content_text(message.content).strip()
    return ""


def parse_judge_json(text: str) -> dict[str, Any]:
    """从裁判输出中提取 JSON 对象。"""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("裁判输出中没有 JSON 对象")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("裁判输出不是 JSON 对象")

    def as_int(value: Any) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    def as_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "1", "是")
        return bool(value)

    supported = as_int(data.get("supported_claims"))
    unsupported = as_int(data.get("unsupported_claims"))
    total = supported + unsupported
    faithfulness = supported / total if total else 1.0

    return {
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "faithfulness": faithfulness,
        "answer_correct": as_bool(data.get("answer_correct")),
        "refused": as_bool(data.get("refused")),
        "reason": str(data.get("reason") or "")[:500],
    }


def selected_contexts(
    parent_contexts: list[str],
    question: str,
    dept_id: str,
) -> list[str]:
    """按生产 generate_node 的同一规则重建实际送入模型的父块。"""
    system_prompt = _render_generate_system_prompt(_dept_display_name(dept_id))
    selection = select_parent_contexts(
        parent_contexts,
        system_prompt=system_prompt,
        question=question,
        max_input_tokens=settings.context_max_input_tokens,
        output_reserve_tokens=settings.llm_max_tokens,
        safety_margin_tokens=settings.context_safety_margin_tokens,
    )
    return list(selection.contexts)


async def judge_answer(
    *,
    question: str,
    reference_answer: str,
    answer: str,
    answerable: bool,
    contexts: list[str],
) -> dict[str, Any]:
    """调用 LLM 裁判，输出结构化指标。"""
    context_text = "\n\n---\n\n".join(contexts)
    if len(context_text) > 20000:
        context_text = context_text[:20000] + "\n\n（上下文已截断）"

    messages = [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"用户问题：\n{question}\n\n"
                f"是否可回答：{'是' if answerable else '否'}\n\n"
                f"标准答案：\n{reference_answer}\n\n"
                f"检索上下文：\n{context_text or '（无检索上下文）'}\n\n"
                f"系统回答：\n{answer or '（空回答）'}"
            )
        ),
    ]
    llm = get_llm()
    response = await llm.ainvoke(messages)
    return parse_judge_json(content_text(response.content))


async def run_item(
    graph: Any,
    item: dict[str, Any],
    run_stamp: str,
) -> dict[str, Any]:
    """执行一道题，返回答案与裁判结果。"""
    item_id = str(item.get("id") or "")
    dept_id = str(item.get("dept_id") or "")
    answerable = bool(item.get("answerable", True))
    question = str(item.get("question") or "").strip()
    turns = item.get("turns")

    if not question and isinstance(turns, list) and turns:
        question = str(turns[-1]).strip()

    if not item_id or not dept_id or not question:
        raise ValueError("题目缺少 id / dept_id / question 或 turns")

    thread_id = f"eval-{run_stamp}-{item_id}"
    config = build_thread_config(thread_id)

    if isinstance(turns, list) and turns:
        user_turns = [str(turn).strip() for turn in turns if str(turn).strip()]
    else:
        user_turns = [question]

    final_state: dict[str, Any] = {}
    started = time.perf_counter()
    for turn in user_turns:
        final_state = await graph.ainvoke(
            create_initial_state(turn, dept_id, role="admin"),
            config=config,
        )

    answer = last_ai_answer(final_state.get("messages", []))
    contexts = selected_contexts(
        final_state.get("parent_contexts", []),
        final_state.get("question", question),
        dept_id,
    )

    judge_error: str | None = None
    judge: dict[str, Any] = {
        "supported_claims": 0,
        "unsupported_claims": 0,
        "faithfulness": 1.0,
        "answer_correct": False,
        "refused": not answer,
        "reason": "",
    }
    try:
        judge = await judge_answer(
            question=question,
            reference_answer=str(item.get("reference_answer") or ""),
            answer=answer,
            answerable=answerable,
            contexts=contexts,
        )
    except Exception as exc:  # noqa: BLE001
        judge_error = f"{type(exc).__name__}: {exc}"

    elapsed = round(time.perf_counter() - started, 2)
    return {
        "id": item_id,
        "type": str(item.get("type") or "text"),
        "dept_id": dept_id,
        "answerable": answerable,
        "question": question,
        "turns": user_turns if isinstance(turns, list) else None,
        "reference_answer": item.get("reference_answer"),
        "answer": answer,
        "retrieval_query": final_state.get("retrieval_query"),
        "query_condensed": final_state.get("query_condensed"),
        "is_relevant": final_state.get("is_relevant"),
        "retry_count": final_state.get("retry_count"),
        "context_usage": final_state.get("context_usage"),
        "contexts_used": len(contexts),
        "elapsed_seconds": elapsed,
        "judge": judge,
        "judge_error": judge_error,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总答案与裁判指标；裁判失败的题不进入质量均值。"""
    judged = [row for row in rows if not row.get("judge_error")]
    answerable = [row for row in judged if row["answerable"]]
    unanswerable = [row for row in judged if not row["answerable"]]

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def quality(rows_subset: list[dict[str, Any]]) -> dict[str, Any]:
        judges = [row["judge"] for row in rows_subset]
        return {
            "count": len(rows_subset),
            "answer_accuracy": mean(
                [1.0 if judge["answer_correct"] else 0.0 for judge in judges]
            ),
            "faithfulness": mean([judge["faithfulness"] for judge in judges]),
            "hallucination_rate": mean(
                [1.0 if judge["unsupported_claims"] > 0 else 0.0 for judge in judges]
            ),
            "refusal_rate": mean(
                [1.0 if judge["refused"] else 0.0 for judge in judges]
            ),
            "unsupported_claims": sum(
                judge["unsupported_claims"] for judge in judges
            ),
            "supported_claims": sum(judge["supported_claims"] for judge in judges),
        }

    by_type: dict[str, Any] = {}
    for item_type in sorted({row["type"] for row in rows}):
        by_type[item_type] = quality(
            [row for row in judged if row["type"] == item_type]
        )

    return {
        "total": len(rows),
        "judged": len(judged),
        "judge_errors": len(rows) - len(judged),
        "answerable": quality(answerable),
        "unanswerable": quality(unanswerable),
        "overall": quality(judged),
        "by_type": by_type,
    }


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_quality_table(summary: dict[str, Any]) -> str:
    lines = [
        "| 指标 | 可回答题 | 不可回答题 | 全部 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("answer_accuracy", "答案准确率"),
        ("faithfulness", "Faithfulness"),
        ("hallucination_rate", "幻觉率（回答级）"),
        ("refusal_rate", "拒答率"),
    ):
        lines.append(
            f"| {label} | {pct(summary['answerable'][key])} | "
            f"{pct(summary['unanswerable'][key])} | {pct(summary['overall'][key])} |"
        )
    lines.append(
        f"| 样本数 | {summary['answerable']['count']} | "
        f"{summary['unanswerable']['count']} | {summary['overall']['count']} |"
    )
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    items = load_items(dataset_path)
    if args.limit:
        items = items[: args.limit]

    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="rag-eval-") as temp_dir:
        checkpoint_path = Path(temp_dir) / "checkpoints.sqlite"
        async with agent_graph_lifespan(checkpoint_path) as graph:
            for index, item in enumerate(items, start=1):
                item_id = item.get("id", f"item-{index}")
                print(f"[{index}/{len(items)}] {item_id} ...", flush=True)
                try:
                    row = await run_item(graph, item, run_stamp)
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "id": item_id,
                        "type": item.get("type"),
                        "dept_id": item.get("dept_id"),
                        "answerable": item.get("answerable", True),
                        "question": item.get("question"),
                        "answer": "",
                        "judge": {},
                        "judge_error": f"{type(exc).__name__}: {exc}",
                    }
                rows.append(row)
                answer_preview = str(row.get("answer") or "")[:80].replace("\n", " ")
                print(f"  answer: {answer_preview or '<空>'}", flush=True)

    summary = summarize(rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"answers-{run_stamp}.json"
    md_path = output_dir / f"answers-{run_stamp}.md"

    json_path.write_text(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "run_stamp": run_stamp,
                "summary": summary,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = [
        "# RAG 答案生成与幻觉率评测",
        "",
        f"- 数据集：`{dataset_path}`",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 题目：{summary['total']}，裁判成功 {summary['judged']}，失败 {summary['judge_errors']}",
        "- 幻觉率口径：回答中存在至少一条无依据陈述的比例；"
        "Faithfulness 为有依据陈述占比。",
        "",
        "## 总体",
        "",
        format_quality_table(summary),
        "",
        "## 按题型",
        "",
    ]
    for item_type, stats in summary["by_type"].items():
        report.extend(
            [
                f"### {item_type}",
                "",
                f"- 样本：{stats['count']}",
                f"- 答案准确率：{pct(stats['answer_accuracy'])}",
                f"- Faithfulness：{pct(stats['faithfulness'])}",
                f"- 幻觉率：{pct(stats['hallucination_rate'])}",
                f"- 拒答率：{pct(stats['refusal_rate'])}",
                "",
            ]
        )

    errors = [row for row in rows if row.get("judge_error")]
    if errors:
        report.extend(["## 裁判失败", ""])
        for row in errors:
            report.append(f"- `{row.get('id')}`：{row.get('judge_error')}")
        report.append("")

    md_path.write_text("\n".join(report), encoding="utf-8")
    print("\n" + "=" * 80)
    print(format_quality_table(summary))
    print(f"\n报告：{md_path}")
    print(f"明细：{json_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 答案生成与幻觉率评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 评测集")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="报告目录")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
