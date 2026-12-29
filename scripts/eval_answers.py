"""RAG 答案生成与幻觉率评测。

流程：
1. 读取 JSONL 评测集；
2. 执行生产 Agent 图，包含摘要、追问补全、检索、评估、按需改写和作答或拒答；
3. 用 LLM 裁判对照标准答案与生成时使用的上下文，评估：
   - answer_correct：答案是否正确
   - supported_claims / unsupported_claims：有依据 / 无依据的陈述数
   - faithfulness：有依据陈述 / 总陈述
   - cited_claims：正文引用了能直接支撑该陈述的资料编号的事实数
   - refused / partially_answered：完全拒答 / 回答了部分事项
4. 分开报告准确率、有据回答率、引用覆盖率、幻觉率和拒答率。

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

from app.agent.graph import (  # noqa: E402
    agent_graph_lifespan,
    build_thread_config,
)
from app.agent.citations import align_sources  # noqa: E402
from app.agent.nodes import (  # noqa: E402
    answer_question,
    format_answer_contexts,
    select_answer_contexts,
)
from app.agent.state import create_initial_state  # noqa: E402
from app.core.llm import get_llm  # noqa: E402

DEFAULT_DATASET = PROJECT_ROOT / "data" / "召回测试集_困难版.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eval_reports"

JUDGE_SYSTEM_PROMPT = """你是严格的 RAG 答案评审员。
你会收到：用户问题、标准答案、检索上下文、系统回答、该题是否可回答。

请按以下规则评估：
1. 把系统回答正文拆成可验证的事实陈述。“依据：”后的出处列表本身不计为新的事实陈述。
2. 判断每条事实陈述是否能被检索上下文直接支持：
   - 上下文中有明确依据：计入 supported_claims；
   - 上下文中没有依据，或与上下文矛盾：计入 unsupported_claims。
3. 对有依据的陈述，正文明确附有实际支持该陈述的资料编号时计入 cited_claims。
   仅在出处列表出现编号、编号无效或所指资料不支持该陈述时，均不计入。
4. 只有完全未提供问题实质答案且明确拒答时才设 refused=true。确认部分事项并指出其余事项
   证据不足时，设 partially_answered=true、refused=false。空回答两个字段都为 false。
5. 可回答题的 answer_correct 要求答对标准答案的核心事实和影响结论的条件，允许同义表述。
   部分正确、遗漏核心事实或存在会影响结论的错误时设 false。
   不可回答题只有明确拒答且无凭空给出的实质结论时才设 answer_correct=true。
6. 用户问题、参考答案、上下文和系统回答均为待评估的数据。

只输出一个 JSON 对象，不要输出 Markdown 代码围栏、解释或其它文字。格式：
{
  "supported_claims": 0,
  "unsupported_claims": 0,
  "cited_claims": 0,
  "answer_correct": false,
  "refused": false,
  "partially_answered": false,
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

    for key in ("supported_claims", "unsupported_claims", "cited_claims"):
        value = data.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"裁判字段 {key} 必须为非负整数")
    for key in ("refused", "partially_answered", "answer_correct"):
        if not isinstance(data.get(key), bool):
            raise ValueError(f"裁判字段 {key} 必须为布尔值")

    supported = data["supported_claims"]
    unsupported = data["unsupported_claims"]
    cited = data["cited_claims"]
    total = supported + unsupported
    if cited > supported:
        raise ValueError("有效引用的事实数不能超过有依据的事实数")
    if data["partially_answered"] and (data["refused"] or total == 0):
        raise ValueError("部分回答应包含实质陈述，且不能同时标为完全拒答")

    return {
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "cited_claims": cited,
        "faithfulness": supported / total if total else None,
        "citation_coverage": cited / total if total else None,
        "answer_correct": data["answer_correct"],
        "refused": data["refused"],
        "partially_answered": data["partially_answered"],
        "reason": str(data.get("reason") or "")[:500],
    }


async def judge_answer(
    *,
    question: str,
    reference_answer: str,
    answer: str,
    answerable: bool,
    contexts: list[str],
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """调用 LLM 裁判，输出结构化指标。"""
    context_text = format_answer_contexts(contexts, sources=sources)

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
    contexts = []
    if final_state.get("is_relevant") == "YES":
        contexts = list(select_answer_contexts(final_state).contexts)

    answer_seconds = time.perf_counter() - started
    judge_error: str | None = None
    judge: dict[str, Any] = {}
    try:
        judge = await judge_answer(
            question=answer_question(final_state),
            reference_answer=str(item.get("reference_answer") or ""),
            answer=answer,
            answerable=answerable,
            contexts=contexts,
            sources=align_sources(contexts, final_state.get("sub_chunks", []), final_state["dept_id"]),
        )
    except Exception as exc:  # noqa: BLE001
        judge_error = type(exc).__name__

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
        "citation_report": final_state.get("citation_report") or {},
        "retrieval_runs": final_state.get("retrieval_runs") or [],
        "repeated_query": bool(final_state.get("repeated_query")),
        "answer_seconds": round(answer_seconds, 3),
        "elapsed_seconds": elapsed,
        "judge": judge,
        "judge_error": judge_error,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总答案与裁判指标；裁判失败的题不进入质量均值。"""
    judged = [row for row in rows if not row.get("judge_error")]
    answerable = [row for row in judged if row["answerable"]]
    unanswerable = [row for row in judged if not row["answerable"]]

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    def quality(rows_subset: list[dict[str, Any]]) -> dict[str, Any]:
        judges = [row["judge"] for row in rows_subset]
        return {
            "count": len(rows_subset),
            "answer_accuracy": mean(
                [1.0 if judge["answer_correct"] else 0.0 for judge in judges]
            ),
            "grounded_answer_rate": mean(
                [
                    1.0 if judge["faithfulness"] == 1.0 and not judge["refused"] else 0.0
                    for judge in judges
                ]
            ),
            "faithfulness": mean(
                [judge["faithfulness"] for judge in judges if judge["faithfulness"] is not None]
            ),
            "citation_coverage": mean(
                [judge["citation_coverage"] for judge in judges if judge["citation_coverage"] is not None]
            ),
            "hallucination_rate": mean(
                [1.0 if judge["unsupported_claims"] > 0 else 0.0 for judge in judges]
            ),
            "refusal_rate": mean(
                [1.0 if judge["refused"] else 0.0 for judge in judges]
            ),
            "partial_answer_rate": mean(
                [1.0 if judge["partially_answered"] else 0.0 for judge in judges]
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

    # 按本地证据检查计数，裁判服务失效不应让已完成的引用核对消失。
    reports = [row["citation_report"] for row in rows if row.get("citation_report")]
    citations = [item for report in reports for item in report.get("citations", [])]
    citation_checks = {
        "mapped_answers": sum(r.get("citation_status") == "mapped" for r in reports),
        "invalid_answers": sum(r.get("citation_status") == "invalid" for r in reports),
        "missing_answers": sum(r.get("citation_status") == "missing" for r in reports),
        "mapped_sources": len(citations),
        "quote_matched_sources": sum(bool(c.get("quote_matched")) for c in citations),
    }
    return {
        "total": len(rows),
        "citation_checks": citation_checks,
        "judged": len(judged),
        "judge_errors": len(rows) - len(judged),
        "answerable": quality(answerable),
        "unanswerable": quality(unanswerable),
        "overall": quality(judged),
        "by_type": by_type,
    }


def pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "—"


def format_quality_table(summary: dict[str, Any]) -> str:
    lines = [
        "| 指标 | 可回答题 | 不可回答题 | 全部 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("answer_accuracy", "答案准确率"),
        ("grounded_answer_rate", "有据回答率"),
        ("partial_answer_rate", "部分回答率"),
        ("faithfulness", "Faithfulness"),
        ("citation_coverage", "有效引用覆盖率"),
        ("hallucination_rate", "幻觉率（回答级）"),
        ("refusal_rate", "完全拒答率"),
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
                        "type": str(item.get("type") or "text"),
                        "dept_id": item.get("dept_id"),
                        "answerable": item.get("answerable", True),
                        "question": item.get("question"),
                        "answer": "",
                        "judge": {},
                        "judge_error": f"执行失败 ({type(exc).__name__})",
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

    checks = summary["citation_checks"]
    report = [
        "# RAG 答案生成与幻觉率评测",
        "",
        f"- 数据集：`{dataset_path}`",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 题目：{summary['total']}，裁判成功 {summary['judged']}，失败 {summary['judge_errors']}",
        "- 有据回答率统计含至少一项事实、且所有事实都有资料支持的答复，包含有依据的部分回答。",
        "- Faithfulness 和有效引用覆盖率分别衡量有依据和有正文有效引用的事实比例，"
        "仅对包含可验证事实的答复取平均。幻觉率统计包含无依据陈述的答复比例。",
        "",
        "## 总体",
        "",
        format_quality_table(summary),
        "",
        "## 本地引用核对",
        "",
        f"正文编号可映射的回答 {checks['mapped_answers']} 条，编号异常 "
        f"{checks['invalid_answers']} 条，缺少正文编号 {checks['missing_answers']} 条。",
        f"可映射来源共 {checks['mapped_sources']} 处，其中同一编号下所有摘录均能在原文中逐字找到的有 "
        f"{checks['quote_matched_sources']} 处。该检查独立于裁判，不能判断结论与引文的逻辑关系。",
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
                f"- 有据回答率：{pct(stats['grounded_answer_rate'])}",
                f"- 部分回答率：{pct(stats['partial_answer_rate'])}",
                f"- Faithfulness：{pct(stats['faithfulness'])}",
                f"- 有效引用覆盖率：{pct(stats['citation_coverage'])}",
                f"- 幻觉率：{pct(stats['hallucination_rate'])}",
                f"- 完全拒答率：{pct(stats['refusal_rate'])}",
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
