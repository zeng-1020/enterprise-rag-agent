"""检索评测脚本：向量 / BM25 / RRF 混合检索。

用法：
    .venv\\Scripts\\python.exe scripts\\eval_retrieval.py
    .venv\\Scripts\\python.exe scripts\\eval_retrieval.py --dataset data\\召回测试题集_三部门.jsonl

评测集为 JSONL，每行至少包含：
    id, dept_id, type, question 或 turns, relevant_doc_ids, answerable

指标（均为文档级相关性）：
- Hit@5：Top-5 是否命中任一相关文档
- Recall@5：Top-5 覆盖的相关文档数 / 相关文档总数
- Precision@5：Top-5 中来自相关文档的分块数 / 返回分块数
- MRR@10：首个相关分块排名的倒数
- nDCG@5：按文档去重后的排序质量

注意：
- 当前只做检索，不调用 LLM 生成答案，因此不计算幻觉率；
- 多轮题默认只使用最后一轮问题，不调用 condense 节点；
- Rerank 未启用时，hybrid_rrf 即最终排序；
- 该脚本只读 Qdrant，不写入数据。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# Windows 系统代理会拦截回环地址；必须在导入 httpx/qdrant 前设置
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost,::1")
os.environ.setdefault("no_proxy", os.environ["NO_PROXY"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.core.hybrid import rrf_fuse  # noqa: E402
from app.core.rerank import get_rerank_client  # noqa: E402
from app.core.retriever import get_retriever  # noqa: E402

DEFAULT_DATASET = PROJECT_ROOT / "data" / "召回测试题集_三部门.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eval_reports"


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL，跳过空行；格式错误直接报错。"""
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


def build_doc_aliases(retriever) -> dict[tuple[str, str], set[str]]:
    """把 doc_id 与 filename 都映射到规范 doc_id。

    某些历史文档的 doc_id 可能与文件名不同（例如 doc_id=string），
    评测集用文件名标注时仍能正确匹配。
    """
    aliases: dict[tuple[str, str], set[str]] = defaultdict(set)
    for doc in retriever.list_documents(limit=1000):
        dept = str(doc.get("dept_id") or "")
        doc_id = str(doc.get("doc_id") or "")
        filename = str(doc.get("filename") or "")
        if not dept or not doc_id:
            continue
        aliases[(dept, doc_id)].add(doc_id)
        if filename:
            aliases[(dept, filename)].add(doc_id)
    return aliases


def resolve_docs(
    item: dict[str, Any],
    aliases: dict[tuple[str, str], set[str]],
) -> set[str]:
    dept = str(item.get("dept_id") or "")
    resolved: set[str] = set()
    for ref in item.get("relevant_doc_ids") or []:
        resolved.update(aliases.get((dept, str(ref)), set()))
    return resolved


def get_query(item: dict[str, Any]) -> str:
    question = item.get("question")
    if isinstance(question, str) and question.strip():
        return question.strip()
    turns = item.get("turns")
    if isinstance(turns, list) and turns:
        last = turns[-1]
        if isinstance(last, str) and last.strip():
            return last.strip()
    return ""


def doc_id_of(chunk: dict[str, Any]) -> str:
    return str(chunk.get("doc_id") or "")


def rank_metrics(
    results: list[dict[str, Any]],
    relevant_docs: set[str],
    k: int = 5,
) -> dict[str, float]:
    """计算单题的文档级指标。"""
    top = results[:k]
    top10 = results[:10]

    if not top:
        return {
            "hit": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
            "ndcg": 0.0,
        }

    top_docs = [doc_id_of(chunk) for chunk in top]
    relevant_in_top = [doc for doc in top_docs if doc in relevant_docs]
    hit = 1.0 if relevant_in_top else 0.0
    recall = len(set(relevant_in_top)) / len(relevant_docs) if relevant_docs else 0.0
    precision = len(relevant_in_top) / len(top)

    mrr = 0.0
    for rank, chunk in enumerate(top10, start=1):
        if doc_id_of(chunk) in relevant_docs:
            mrr = 1.0 / rank
            break

    # nDCG@5：按文档去重，二值相关性
    seen_docs: list[str] = []
    for doc in top_docs:
        if doc not in seen_docs:
            seen_docs.append(doc)
    dcg = sum(
        1.0 / math.log2(index + 2)
        for index, doc in enumerate(seen_docs)
        if doc in relevant_docs
    )
    ideal_hits = min(len(relevant_docs), k)
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0

    return {
        "hit": hit,
        "recall": recall,
        "precision": precision,
        "mrr": mrr,
        "ndcg": ndcg,
    }


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"hit": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}
    keys = ("hit", "recall", "precision", "mrr", "ndcg")
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_metrics_table(summary: dict[str, dict[str, float]]) -> str:
    lines = [
        "| 方法 | Hit@5 | Recall@5 | Precision@5 | MRR@10 | nDCG@5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, metrics in summary.items():
        lines.append(
            f"| {method} | {pct(metrics['hit'])} | {pct(metrics['recall'])} | "
            f"{pct(metrics['precision'])} | {metrics['mrr']:.4f} | "
            f"{metrics['ndcg']:.4f} |"
        )
    return "\n".join(lines)


def rerank_fused(
    query: str,
    fused: list[dict[str, Any]],
    top_k: int,
) -> tuple[list[dict[str, Any]], bool]:
    """对 RRF 候选做 Rerank；失败时回退到原顺序。"""
    reranker = get_rerank_client()
    if not reranker.enabled or not fused:
        return fused[:top_k], False

    documents = [
        chunk.get("text") if isinstance(chunk.get("text"), str) else ""
        for chunk in fused
    ]
    ranked = reranker.rerank(query, documents, top_n=top_k)
    if not ranked:
        return fused[:top_k], False

    results: list[dict[str, Any]] = []
    for index, score in ranked:
        item = dict(fused[index])
        item["rrf_score"] = item.get("score")
        item["rerank_score"] = round(score, 6)
        item["score"] = round(score, 6)
        results.append(item)
    return results, True


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 检索评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 评测集")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="报告目录")
    parser.add_argument("--top-k", type=int, default=5, help="指标截断位置")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    items = load_dataset(dataset_path)
    retriever = get_retriever()
    aliases = build_doc_aliases(retriever)

    answerable = [item for item in items if item.get("answerable", True)]
    unanswerable = [item for item in items if not item.get("answerable", True)]

    reranker = get_rerank_client()
    rerank_on = reranker.enabled
    method_names = ["vector", "bm25", "hybrid_rrf"]
    if rerank_on:
        method_names.append("hybrid_rerank")

    per_query: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    method_rows: dict[str, list[dict[str, float]]] = {
        method: [] for method in method_names
    }
    grouped_rows: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: {method: [] for method in method_names}
    )

    started = time.perf_counter()
    for index, item in enumerate(answerable, start=1):
        item_id = str(item.get("id") or f"item-{index}")
        dept_id = str(item.get("dept_id") or "")
        query = get_query(item)
        relevant_docs = resolve_docs(item, aliases)

        if not query or not dept_id:
            unresolved.append({"id": item_id, "reason": "缺少 question/turns 或 dept_id"})
            continue
        if not relevant_docs:
            unresolved.append(
                {
                    "id": item_id,
                    "reason": "relevant_doc_ids 无法映射到当前有效文档",
                    "refs": item.get("relevant_doc_ids"),
                }
            )
            continue

        vector_results = retriever.search(
            query=query,
            dept_id=dept_id,
            top_k=settings.vector_top_k,
        )
        bm25_results = retriever.bm25_search(
            query=query,
            dept_id=dept_id,
            top_k=settings.bm25_top_k,
        )
        hybrid_results = rrf_fuse(
            [vector_results, bm25_results],
            k=settings.rrf_k,
        )

        method_results = {
            "vector": vector_results,
            "bm25": bm25_results,
            "hybrid_rrf": hybrid_results,
        }
        if rerank_on:
            reranked, rerank_applied = rerank_fused(
                query, hybrid_results, settings.final_top_k
            )
            method_results["hybrid_rerank"] = reranked
        else:
            rerank_applied = False

        item_type = str(item.get("type") or "text")
        row: dict[str, Any] = {
            "id": item_id,
            "type": item_type,
            "dept_id": dept_id,
            "query": query,
            "relevant_docs": sorted(relevant_docs),
            "rerank_applied": rerank_applied,
            "methods": {},
        }

        for method, results in method_results.items():
            metrics = rank_metrics(results, relevant_docs, k=args.top_k)
            method_rows[method].append(metrics)
            grouped_rows[item_type][method].append(metrics)
            row["methods"][method] = {
                **metrics,
                "top_docs": [doc_id_of(chunk) for chunk in results[: args.top_k]],
            }

        per_query.append(row)
        if index % 10 == 0:
            print(f"进度：{index}/{len(answerable)}")

    overall_summary = {
        method: mean_metrics(rows) for method, rows in method_rows.items()
    }
    grouped_summary = {
        item_type: {
            method: mean_metrics(rows)
            for method, rows in methods.items()
        }
        for item_type, methods in grouped_rows.items()
    }

    final_method = "hybrid_rerank" if rerank_on else "hybrid_rrf"
    failures = [
        row
        for row in per_query
        if row["methods"][final_method]["hit"] == 0.0
    ]

    elapsed = time.perf_counter() - started
    print("=" * 80)
    print(f"数据集：{dataset_path}")
    print(
        f"题目：{len(items)}（可回答 {len(answerable)}，不可回答 {len(unanswerable)}，"
        f"无法映射 {len(unresolved)}）"
    )
    print(
        "配置："
        f"VECTOR_TOP_K={settings.vector_top_k}, BM25_TOP_K={settings.bm25_top_k}, "
        f"FINAL_TOP_K={settings.final_top_k}, RRF_K={settings.rrf_k}, "
        f"Rerank={'on' if rerank_on else 'off'}"
    )
    print(f"耗时：{elapsed:.2f}s")
    print("\n总体（文档级相关性）：")
    print(format_metrics_table(overall_summary))

    print("\n按题型：")
    for item_type, summary in sorted(grouped_summary.items()):
        print(f"\n[{item_type}]")
        print(format_metrics_table(summary))

    if failures:
        print(f"\n{final_method} 未命中题目：{len(failures)}")
        for row in failures[:10]:
            print(
                f"  - {row['id']} ({row['type']}, {row['dept_id']}): "
                f"{row['query'][:60]} | 期望={row['relevant_docs']} | "
                f"实际={row['methods'][final_method]['top_docs']}"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = output_dir / f"retrieval-{stamp}.md"
    summary_path = output_dir / f"retrieval-{stamp}.json"

    report_lines = [
        "# RAG 检索评测报告",
        "",
        f"- 数据集：`{dataset_path}`",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 题目：{len(items)}（可回答 {len(answerable)}，不可回答 {len(unanswerable)}，无法映射 {len(unresolved)}）",
        f"- 配置：VECTOR_TOP_K={settings.vector_top_k}, BM25_TOP_K={settings.bm25_top_k}, "
        f"FINAL_TOP_K={settings.final_top_k}, RRF_K={settings.rrf_k}, "
        f"Rerank={'on' if rerank_on else 'off'}",
        f"- 耗时：{elapsed:.2f}s",
        "- 说明：multiturn 使用最后一轮问题，未调用 condense；相关性为文档级；"
        f"Rerank={'已启用' if rerank_on else '未启用'}。",
        "",
        "## 总体",
        "",
        format_metrics_table(overall_summary),
        "",
        "## 按题型",
        "",
    ]
    for item_type, summary in sorted(grouped_summary.items()):
        report_lines.extend([f"### {item_type}", "", format_metrics_table(summary), ""])
    if failures:
        report_lines.extend([f"## {final_method} 未命中题目", ""])
        for row in failures:
            report_lines.append(
                f"- `{row['id']}`（{row['type']}，{row['dept_id']}）："
                f"{row['query']}；期望 `{row['relevant_docs']}`；"
                f"实际 `{row['methods'][final_method]['top_docs']}`"
            )
        report_lines.append("")

    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "summary": overall_summary,
                "by_type": grouped_summary,
                "unresolved": unresolved,
                "failures": failures,
                "per_query": per_query,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n报告：{report_path}")
    print(f"明细：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
