"""图片题召回评测。

针对含图片/扫描页的 PDF 问题，评估检索结果是否同时满足：
1. 命中正确文档；
2. Top-k 上下文包含图片中的关键内容（answer_keywords）；
3. 如果结果中带页码标记，额外统计页码命中。

用法：
    .venv\\Scripts\\python.exe scripts\\eval_image_recall.py
    .venv\\Scripts\\python.exe scripts\\eval_image_recall.py --dataset data\\图片题专用测试集.jsonl

说明：
- 指标基于当前已入库的 OCR 结果，不会重新触发 OCR；
- 图片区域 OCR 的文本不一定带页码，因此 page_hit 只作为辅助指标；
- answer_keywords 必须来自图片内部，不能是正文也有的通用词，否则会高估图片召回。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost,::1")
os.environ.setdefault("no_proxy", os.environ["NO_PROXY"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qm  # noqa: E402

from app.config import settings  # noqa: E402
from app.core.hybrid import rrf_fuse  # noqa: E402
from app.core.rerank import get_rerank_client  # noqa: E402
from app.core.retriever import get_retriever  # noqa: E402

DEFAULT_DATASET = PROJECT_ROOT / "data" / "图片题专用测试集.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "eval_reports"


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


def normalize(text: str) -> str:
    """去掉空白并转小写，兼容 OCR 把 16% 识别成 16 % 的情况。"""
    return re.sub(r"\s+", "", text).lower()


def result_doc(chunk: dict[str, Any]) -> str:
    return str(chunk.get("doc_id") or "")


def evidence_text(chunks: list[dict[str, Any]]) -> str:
    """拼接 Top-k 的父块与子块文本，作为图片证据匹配范围。"""
    parts: list[str] = []
    for chunk in chunks:
        parent = chunk.get("parent_text")
        text = chunk.get("text")
        if isinstance(parent, str) and parent.strip():
            parts.append(parent)
        elif isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def page_hit(chunks: list[dict[str, Any]], pages: list[int]) -> bool:
    """检查证据文本里是否出现相关页码标记。"""
    if not pages:
        return False
    text = evidence_text(chunks)
    for page in pages:
        patterns = (
            rf"第\s*0*{page}\s*页",
            rf"##\s*第\s*0*{page}\s*页",
            rf"page\s*0*{page}\b",
        )
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            return True
    return False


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


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def build_doc_text_loader() -> Any:
    """返回按 (dept_id, doc_id) 读取全部有效分块文本的函数。"""
    api_key = (
        settings.qdrant_api_key.get_secret_value()
        if settings.qdrant_api_key
        else None
    )
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        timeout=settings.qdrant_timeout,
        check_compatibility=False,
    )
    collection = f"{settings.qdrant_collection_prefix}_chunks"
    cache: dict[tuple[str, str], str] = {}

    def load(dept_id: str, doc_id: str) -> str:
        key = (dept_id, doc_id)
        if key in cache:
            return cache[key]
        points, _ = client.scroll(
            collection_name=collection,
            scroll_filter=qm.Filter(
                must=[
                    qm.FieldCondition(
                        key="dept_id", match=qm.MatchValue(value=dept_id)
                    ),
                    qm.FieldCondition(
                        key="doc_id", match=qm.MatchValue(value=doc_id)
                    ),
                    qm.FieldCondition(
                        key="is_active", match=qm.MatchValue(value=True)
                    ),
                ]
            ),
            limit=1000,
            with_payload=True,
        )
        parts: list[str] = []
        for point in points:
            payload = point.payload or {}
            text = payload.get("parent_text") or payload.get("text") or ""
            if isinstance(text, str) and text:
                parts.append(text)
        cache[key] = "\n".join(parts)
        return cache[key]

    return load


def main() -> int:
    parser = argparse.ArgumentParser(description="图片题召回评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 数据集")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="报告目录")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    items = load_items(dataset_path)
    answerable = [item for item in items if item.get("answerable", True)]
    skipped = [item for item in items if not item.get("answerable", True)]

    retriever = get_retriever()
    aliases = build_doc_aliases(retriever)
    load_doc_text = build_doc_text_loader()
    reranker = get_rerank_client()
    methods = ["vector", "bm25", "hybrid_rrf"]
    if reranker.enabled:
        methods.append("hybrid_rerank")

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(answerable, start=1):
        item_id = str(item.get("id") or f"item-{index}")
        dept_id = str(item.get("dept_id") or "")
        question = str(item.get("question") or "").strip()
        relevant_docs = resolve_docs(item, aliases)
        keywords = [
            str(keyword).strip()
            for keyword in (item.get("answer_keywords") or [])
            if str(keyword).strip()
        ]
        pages = [int(page) for page in (item.get("relevant_pages") or [])]

        if not question or not dept_id or not relevant_docs:
            print(f"跳过无法映射题目：{item_id}")
            continue

        # OCR 全库覆盖：用于区分“检索没召回”与“OCR 根本没识别出来”
        indexed_text = normalize(
            "\n".join(
                load_doc_text(dept_id, doc_id)
                for doc_id in sorted(relevant_docs)
            )
        )
        norm_keywords = [normalize(keyword) for keyword in keywords]
        indexed_present = [
            keyword for keyword in norm_keywords if keyword in indexed_text
        ]
        indexed_any = bool(indexed_present)
        indexed_all = bool(norm_keywords) and len(indexed_present) == len(
            norm_keywords
        )
        missing_from_index = [
            keyword
            for keyword, norm in zip(keywords, norm_keywords)
            if norm not in indexed_text
        ]

        vector_results = retriever.search(
            query=question,
            dept_id=dept_id,
            top_k=settings.vector_top_k,
        )
        bm25_results = retriever.bm25_search(
            query=question,
            dept_id=dept_id,
            top_k=settings.bm25_top_k,
        )
        fused = rrf_fuse([vector_results, bm25_results], k=settings.rrf_k)
        method_results = {
            "vector": vector_results,
            "bm25": bm25_results,
            "hybrid_rrf": fused,
        }
        if reranker.enabled:
            method_results["hybrid_rerank"] = rerank_fused(
                question, fused, args.top_k
            )

        row: dict[str, Any] = {
            "id": item_id,
            "dept_id": dept_id,
            "question": question,
            "reference_answer": item.get("reference_answer"),
            "keywords": keywords,
            "pages": pages,
            "relevant_docs": sorted(relevant_docs),
            "indexed_any_keyword": indexed_any,
            "indexed_all_keywords": indexed_all,
            "missing_from_index": missing_from_index,
            "methods": {},
        }

        for method, results in method_results.items():
            top = results[: args.top_k]
            text = normalize(evidence_text(top))
            present = [keyword for keyword in norm_keywords if keyword in text]
            all_keywords = bool(norm_keywords) and len(present) == len(norm_keywords)
            any_keyword = bool(present)
            doc_hit = any(result_doc(chunk) in relevant_docs for chunk in top)
            row["methods"][method] = {
                "doc_hit": doc_hit,
                "any_keyword": any_keyword,
                "all_keywords": all_keywords,
                "doc_and_evidence": doc_hit and all_keywords,
                "page_hit": page_hit(top, pages),
                "missing_keywords": [
                    keyword
                    for keyword, norm in zip(keywords, norm_keywords)
                    if norm not in text
                ],
                "top_docs": [result_doc(chunk) for chunk in top],
            }

        rows.append(row)
        print(f"[{index}/{len(answerable)}] {item_id} 完成")

    summary: dict[str, dict[str, float]] = {}
    for method in methods:
        method_rows = [row["methods"][method] for row in rows]
        summary[method] = {
            key: (
                sum(1.0 for row in method_rows if row[key]) / len(method_rows)
                if method_rows
                else 0.0
            )
            for key in (
                "doc_hit",
                "any_keyword",
                "all_keywords",
                "doc_and_evidence",
                "page_hit",
            )
        }

    indexed_coverage = {
        "any_keyword": (
            sum(1.0 for row in rows if row["indexed_any_keyword"]) / len(rows)
            if rows
            else 0.0
        ),
        "all_keywords": (
            sum(1.0 for row in rows if row["indexed_all_keywords"]) / len(rows)
            if rows
            else 0.0
        ),
    }

    print("\n" + "=" * 80)
    print(f"数据集：{dataset_path}")
    print(f"图片题：{len(items)}（可回答 {len(answerable)}，跳过不可回答 {len(skipped)}）")
    print(
        f"配置：VECTOR_TOP_K={settings.vector_top_k}, BM25_TOP_K={settings.bm25_top_k}, "
        f"TopK={args.top_k}, Rerank={'on' if reranker.enabled else 'off'}"
    )
    print(
        f"\nOCR 全库覆盖：任意关键词 {pct(indexed_coverage['any_keyword'])}，"
        f"全部关键词 {pct(indexed_coverage['all_keywords'])}"
    )
    print("图片召回指标：")
    print("| 方法 | 文档命中 | 任意关键词 | 全部关键词 | 文档+全部证据 | 页码命中 |")
    print("|---|---:|---:|---:|---:|---:|")
    for method in methods:
        stats = summary[method]
        print(
            f"| {method} | {pct(stats['doc_hit'])} | {pct(stats['any_keyword'])} | "
            f"{pct(stats['all_keywords'])} | {pct(stats['doc_and_evidence'])} | "
            f"{pct(stats['page_hit'])} |"
        )

    failures = [
        row
        for row in rows
        if not row["methods"][methods[-1]]["doc_and_evidence"]
    ]
    if failures:
        print(f"\n最终方法未覆盖全部图片证据：{len(failures)} 题")
        for row in failures:
            stats = row["methods"][methods[-1]]
            print(
                f"  - {row['id']}: {row['question'][:50]} | "
                f"缺失关键词={stats['missing_keywords']} | "
                f"OCR全库缺失={row['missing_from_index']} | TopDocs={stats['top_docs']}"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = output_dir / f"image-recall-{stamp}.json"
    md_path = output_dir / f"image-recall-{stamp}.md"
    json_path.write_text(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "summary": summary,
                "indexed_coverage": indexed_coverage,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = [
        "# 图片题召回评测",
        "",
        f"- 数据集：`{dataset_path}`",
        f"- 时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 图片题：{len(items)}（可回答 {len(answerable)}，跳过不可回答 {len(skipped)}）",
        f"- 配置：VECTOR_TOP_K={settings.vector_top_k}, BM25_TOP_K={settings.bm25_top_k}, "
        f"TopK={args.top_k}, Rerank={'on' if reranker.enabled else 'off'}",
        (
            f"- OCR 全库覆盖：任意关键词 {pct(indexed_coverage['any_keyword'])}，"
            f"全部关键词 {pct(indexed_coverage['all_keywords'])}"
        ),
        "",
        "口径：",
        "- 文档命中：Top-k 中出现正确文档；",
        "- 任意/全部关键词：Top-k 上下文包含 1 个 / 全部 answer_keywords；",
        "- 文档+全部证据：同时命中正确文档且包含全部关键词；",
        "- 页码命中：上下文中出现相关页码标记（图片区域 OCR 不一定带页码）；",
        "- OCR 全库覆盖：全部有效分块的 OCR 文本是否包含关键词，"
        "用于区分“检索未召回”与“OCR 根本没识别出来”。",
        "",
        "| 方法 | 文档命中 | 任意关键词 | 全部关键词 | 文档+全部证据 | 页码命中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        stats = summary[method]
        report.append(
            f"| {method} | {pct(stats['doc_hit'])} | {pct(stats['any_keyword'])} | "
            f"{pct(stats['all_keywords'])} | {pct(stats['doc_and_evidence'])} | "
            f"{pct(stats['page_hit'])} |"
        )

    if failures:
        report.extend(["", "## 未覆盖全部图片证据", ""])
        for row in failures:
            stats = row["methods"][methods[-1]]
            report.append(
                f"- `{row['id']}`：{row['question']}；"
                f"缺失关键词 `{stats['missing_keywords']}`；"
                f"OCR 全库缺失 `{row['missing_from_index']}`；"
                f"TopDocs `{row['methods'][methods[-1]]['top_docs']}`"
            )

    md_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\n报告：{md_path}")
    print(f"明细：{json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
