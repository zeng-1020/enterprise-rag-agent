"""查询扩展检索评测：1 条查询 vs 2 条 / 3 条查询。

定义：
- 1 条：原始问题；
- 2 条：原始问题 + 1 条 LLM 扩展查询；
- 3 条：原始问题 + 2 条 LLM 扩展查询。

检索流程保持一致：
    每条查询分别做向量 Top-10 + BM25 Top-10
    → 所有查询的候选一起 RRF 融合
    → 用原始问题做 Rerank
    → 取 Top-5

用法：
    .venv\\Scripts\\python.exe scripts\\eval_query_expansion.py
    .venv\\Scripts\\python.exe scripts\\eval_query_expansion.py --limit 2

注意：
- 该脚本会调用 LLM（生成扩展查询）、Embedding、Qdrant 和 Rerank；
- 只评测检索指标，不生成最终答案；
- 扩展查询失败时自动退化为原始问题。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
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

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from app.config import settings  # noqa: E402
from app.core.hybrid import rrf_fuse  # noqa: E402
from app.core.llm import get_llm  # noqa: E402
from app.core.rerank import get_rerank_client  # noqa: E402
from app.core.retriever import get_retriever  # noqa: E402

DEFAULT_DATASET = PROJECT_ROOT / "data" / "召回测试集_困难版.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eval_reports"

EXPANSION_SYSTEM_PROMPT = """你是企业知识库的检索查询扩展助手。
给定用户问题，请生成 2 条互补的检索查询：
1. 一条补充同义词、缩写或领域术语；
2. 一条补充可能出现的制度名称、章节标题或具体对象；
3. 保持原意，不要回答问题，不要编造事实；
4. 只输出 JSON 字符串数组，例如 ["查询1", "查询2"]，不要输出解释。"""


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
        if isinstance(item, dict):
            items.append(item)
    return items


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content or "")


def parse_queries(text: str) -> list[str]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start >= 0 and end > start:
            data = json.loads(cleaned[start : end + 1])
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
    except Exception:
        pass
    # 兜底：按行解析，去掉编号和列表符号
    queries: list[str] = []
    for line in cleaned.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)、])\s*", "", line).strip()
        if line:
            queries.append(line)
    return queries


def query_norm(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


async def expand_queries(question: str, dept_id: str) -> list[str]:
    llm = get_llm()
    response = await llm.ainvoke(
        [
            SystemMessage(content=EXPANSION_SYSTEM_PROMPT),
            HumanMessage(
                content=f"部门：{dept_id}\n用户问题：{question}\n请生成 2 条扩展查询。"
            ),
        ]
    )
    candidates = parse_queries(content_text(response.content))
    seen = {query_norm(question)}
    result: list[str] = []
    for query in candidates:
        normalized = query_norm(query)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(query)
        if len(result) >= 2:
            break
    return result


def build_doc_aliases(retriever) -> dict[tuple[str, str], set[str]]:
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


def resolve_docs(item: dict[str, Any], aliases) -> set[str]:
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
        return str(turns[-1]).strip()
    return ""


def rerank_fused(query: str, fused: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    reranker = get_rerank_client()
    if not reranker.enabled or not fused:
        return fused[:top_k]
    documents = [
        chunk.get("text") if isinstance(chunk.get("text"), str) else ""
        for chunk in fused
    ]
    ranked = reranker.rerank(query, documents, top_n=top_k)
    if not ranked:
        return fused[:top_k]
    results: list[dict[str, Any]] = []
    for index, score in ranked:
        item = dict(fused[index])
        item["rrf_score"] = item.get("score")
        item["rerank_score"] = round(score, 6)
        item["score"] = round(score, 6)
        results.append(item)
    return results


def retrieve(
    retriever,
    queries: list[str],
    dept_id: str,
    rerank_query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    result_lists: list[list[dict[str, Any]]] = []
    for query in queries:
        result_lists.append(
            retriever.search(
                query=query,
                dept_id=dept_id,
                top_k=settings.vector_top_k,
            )
        )
        result_lists.append(
            retriever.bm25_search(
                query=query,
                dept_id=dept_id,
                top_k=settings.bm25_top_k,
            )
        )
    fused = rrf_fuse(result_lists, k=settings.rrf_k)
    return rerank_fused(rerank_query, fused, top_k)


def doc_id_of(chunk: dict[str, Any]) -> str:
    return str(chunk.get("doc_id") or "")


def rank_metrics(
    results: list[dict[str, Any]],
    relevant_docs: set[str],
    k: int,
) -> dict[str, float]:
    top = results[:k]
    top10 = results[:10]
    if not top:
        return {"hit": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}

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
    keys = ("hit", "recall", "precision", "mrr", "ndcg")
    if not rows:
        return {key: 0.0 for key in keys}
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_table(summary: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| 方案 | 查询数 | Hit@5 | Recall@5 | Precision@5 | MRR@10 | nDCG@5 | 平均扩展耗时 | 平均检索耗时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in summary.items():
        metrics = stats["metrics"]
        lines.append(
            f"| {name} | {stats['query_count']:.2f} | {pct(metrics['hit'])} | "
            f"{pct(metrics['recall'])} | {pct(metrics['precision'])} | "
            f"{metrics['mrr']:.4f} | {metrics['ndcg']:.4f} | "
            f"{stats['expansion_seconds']:.2f}s | {stats['retrieval_seconds']:.2f}s |"
        )
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    items = [x for x in load_items(dataset_path) if x.get("answerable", True)]
    if args.limit:
        items = items[: args.limit]

    retriever = get_retriever()
    aliases = build_doc_aliases(retriever)

    variants = {
        "baseline_1": {"extras": 0, "rows": [], "expansion_seconds": 0.0, "retrieval_seconds": 0.0, "query_counts": []},
        "expansion_2": {"extras": 1, "rows": [], "expansion_seconds": 0.0, "retrieval_seconds": 0.0, "query_counts": []},
        "expansion_3": {"extras": 2, "rows": [], "expansion_seconds": 0.0, "retrieval_seconds": 0.0, "query_counts": []},
    }
    per_item: list[dict[str, Any]] = []
    expansion_failures = 0

    for index, item in enumerate(items, start=1):
        item_id = str(item.get("id") or f"item-{index}")
        dept_id = str(item.get("dept_id") or "")
        question = get_query(item)
        relevant_docs = resolve_docs(item, aliases)
        if not question or not dept_id or not relevant_docs:
            print(f"跳过无法映射题目：{item_id}")
            continue

        expansion_started = time.perf_counter()
        try:
            extras = await expand_queries(question, dept_id)
        except Exception as exc:  # noqa: BLE001
            expansion_failures += 1
            print(f"[{item_id}] 扩展失败：{type(exc).__name__}: {exc}")
            extras = []
        expansion_seconds = time.perf_counter() - expansion_started

        row: dict[str, Any] = {
            "id": item_id,
            "dept_id": dept_id,
            "question": question,
            "extras": extras,
            "variants": {},
        }

        for name, variant in variants.items():
            extra_count = variant["extras"]
            queries = [question] + extras[:extra_count]
            started = time.perf_counter()
            results = retrieve(
                retriever,
                queries,
                dept_id,
                rerank_query=question,
                top_k=args.top_k,
            )
            elapsed = time.perf_counter() - started
            metrics = rank_metrics(results, relevant_docs, args.top_k)
            variant["rows"].append(metrics)
            variant["query_counts"].append(len(queries))
            if extra_count > 0:
                variant["expansion_seconds"] += expansion_seconds
            variant["retrieval_seconds"] += elapsed
            row["variants"][name] = {
                **metrics,
                "queries": queries,
                "retrieval_seconds": round(elapsed, 3),
                "top_docs": [doc_id_of(chunk) for chunk in results[: args.top_k]],
            }

        per_item.append(row)
        print(
            f"[{index}/{len(items)}] {item_id} 完成 | extras={len(extras)} | "
            f"query_counts="
            f"{[len(v['queries']) for v in row['variants'].values()]}"
        )

    summary: dict[str, dict[str, Any]] = {}
    for name, variant in variants.items():
        count = len(variant["rows"]) or 1
        summary[name] = {
            "query_count": sum(variant["query_counts"]) / count,
            "metrics": mean_metrics(variant["rows"]),
            "expansion_seconds": variant["expansion_seconds"] / count,
            "retrieval_seconds": variant["retrieval_seconds"] / count,
        }

    print("\n" + "=" * 100)
    print(f"数据集：{dataset_path}")
    print(f"可回答题：{len(per_item)}，扩展失败：{expansion_failures}")
    print(
        f"配置：VECTOR_TOP_K={settings.vector_top_k}, BM25_TOP_K={settings.bm25_top_k}, "
        f"TopK={args.top_k}, Rerank={'on' if get_rerank_client().enabled else 'off'}"
    )
    print("\n检索指标：")
    print(format_table(summary))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = output_dir / f"query-expansion-{stamp}.json"
    md_path = output_dir / f"query-expansion-{stamp}.md"
    payload = {
        "dataset": str(dataset_path),
        "summary": summary,
        "expansion_failures": expansion_failures,
        "rows": per_item,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report = [
        "# 查询扩展检索评测",
        "",
        f"- 数据集：`{dataset_path}`",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 可回答题：{len(per_item)}，扩展失败：{expansion_failures}",
        f"- 配置：VECTOR_TOP_K={settings.vector_top_k}, BM25_TOP_K={settings.bm25_top_k}, "
        f"TopK={args.top_k}, Rerank={'on' if get_rerank_client().enabled else 'off'}",
        "",
        "定义：",
        "- `baseline_1`：原始问题；",
        "- `expansion_2`：原始问题 + 1 条 LLM 扩展查询；",
        "- `expansion_3`：原始问题 + 2 条 LLM 扩展查询；",
        "- 每条查询分别做向量/BM25 召回，全部候选 RRF 融合后，用原始问题 Rerank。",
        "",
        format_table(summary),
    ]
    md_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\n报告：{md_path}")
    print(f"明细：{json_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="查询扩展检索评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 数据集")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="报告目录")
    parser.add_argument("--top-k", type=int, default=5, help="指标截断位置")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用）")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
