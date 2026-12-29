"""本机检查标注、文本和关键词检索。默认解析 PDF，--source qdrant 仅读本机有效分块。"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.core.bm25 import BM25Index  # noqa: E402
from app.core.chunking import process_document  # noqa: E402
from app.core.hybrid import parent_context_text, rank_parent_chunks, rrf_fuse  # noqa: E402
from app.core.ocr import OcrConfig, extract_markdown  # noqa: E402
from app.core.retriever import DOCUMENT_SCAN_PAGE_SIZE, MAX_BM25_DOCUMENTS  # noqa: E402
from app.core.tenant import normalize_dept_id  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402
from scripts.eval_retrieval import get_query, load_dataset  # noqa: E402


def normalize(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).casefold().split())


def contains_all(chunks: list[dict], doc_ids: set[str], keywords: set[str]) -> bool:
    """只在标注的文件中匹配，不能跨块拼出并不存在的词。"""
    texts = {normalize(parent_context_text(c)) for c in chunks if c["doc_id"] in doc_ids}
    return bool(keywords) and all(any(keyword in text for text in texts) for keyword in keywords)


def pdf_corpus(items: list[dict], directory: Path, ocr: str) -> dict[str, list[dict]]:
    # 只读取给定目录里与文件名完全匹配的 PDF，题集内容不作为路径。
    files = {p.name: p for p in directory.glob("*.pdf") if p.is_file()}
    corpus: dict[str, list[dict]] = defaultdict(list)
    loaded = set()
    for row in items:
        dept = normalize_dept_id(row["dept_id"])
        for name in row.get("relevant_doc_ids", []):
            if name not in files or (dept, name) in loaded:
                continue
            text, report = extract_markdown(files[name], OcrConfig(mode=ocr))
            chunks = process_document(text, dept, page_spans=report.page_spans)
            corpus[dept].extend(dict(c, doc_id=name) for c in chunks)
            loaded.add((dept, name))
    return corpus


def qdrant_corpus(items: list[dict]) -> dict[str, list[dict]]:
    """只执行分部门 scroll。绕开会初始化集合与索引的应用检索器，不读取向量。"""
    url = urlsplit(settings.qdrant_url)
    if url.hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("本地证据检查只接受本机 Qdrant 地址")
    corpus = defaultdict(list)
    key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    with closing(QdrantClient(url=settings.qdrant_url, api_key=key or None, trust_env=False,
                              timeout=settings.qdrant_timeout, check_compatibility=False)) as client:
        for dept in sorted({normalize_dept_id(row["dept_id"]) for row in items}):
            scope = models.Filter(must=[
                models.FieldCondition(key="dept_id", match=models.MatchValue(value=dept)),
                models.FieldCondition(key="is_active", match=models.MatchValue(value=True)),
            ])
            offset = None
            while True:
                points, offset = client.scroll(
                    collection_name=f"{settings.qdrant_collection_prefix}_chunks",
                    scroll_filter=scope, limit=DOCUMENT_SCAN_PAGE_SIZE, offset=offset,
                    with_payload=["dept_id", "doc_id", "filename", "is_active",
                                  "text", "parent_id", "parent_text"],
                    with_vectors=False,
                )
                for point in points:
                    c = point.payload or {}
                    if (c.get("dept_id") == dept and c.get("is_active") is True
                            and c.get("doc_id") and str(c.get("text") or "").strip()):
                        corpus[dept].append(c)
                if offset is None:
                    break
                if len(corpus[dept]) >= MAX_BM25_DOCUMENTS:
                    raise ValueError("单部门超过 BM25 容量，请分批评测，避免使用不完整分母")
    return corpus


def evaluate(items: list[dict], corpus: dict[str, list[dict]]) -> list[dict]:
    aliases = defaultdict(set)
    for dept, chunks in corpus.items():
        for chunk in chunks:
            for ref in (chunk.get("filename"), chunk["doc_id"]):
                if ref:
                    aliases[(dept, ref)].add(chunk["doc_id"])
    indexes = {dept: BM25Index(chunks) for dept, chunks in corpus.items()}
    rows = []
    for row in items:
        dept = normalize_dept_id(row["dept_id"])
        refs = set(row.get("relevant_doc_ids") or [])
        keywords = {normalize(k) for k in row.get("answer_keywords") or [] if k.strip()}
        if not row.get("answerable", True) or not keywords or not refs:
            continue
        if any(len(aliases[dept, name]) != 1 for name in refs):
            continue
        docs = set().union(*(aliases[dept, name] for name in refs))
        question = get_query(row)
        if not question:
            continue
        results = indexes[dept].search(question, top_k=settings.bm25_top_k)
        ranked = rank_parent_chunks(
            question, rrf_fuse([results], k=settings.rrf_k), 5, use_rerank=False
        )
        metrics = {
            "indexed": contains_all(corpus[dept], docs, keywords),
            "doc_hit5": any(c["doc_id"] in docs for c in ranked),
            "top3": contains_all(ranked[:3], docs, keywords),
            "top5": contains_all(ranked[:5], docs, keywords),
        }
        rows.append({"id": row["id"], **metrics})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "召回测试集_困难版.jsonl")
    parser.add_argument("--source", choices=("pdf", "qdrant"), default="pdf")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data" / "source_pdfs")
    parser.add_argument("--ocr", choices=("off", "auto"), default="off")
    args = parser.parse_args()
    items = load_dataset(args.dataset)
    if args.source == "qdrant":
        if args.ocr != "off":
            parser.error("读取已有索引时不能重新执行 OCR")
        corpus = qdrant_corpus(items)
    else:
        corpus = pdf_corpus(items, args.pdf_dir, args.ocr)
    rows = evaluate(items, corpus)
    if not rows:
        parser.error("没有同时具备可用文档、问题和关键词标注的可回答题")
    loaded = {(dept, c["doc_id"]) for dept, chunks in corpus.items() for c in chunks}
    source = "本机 Qdrant" if args.source == "qdrant" else f"PDF OCR={args.ocr}"
    print(f"{source}，文档 {len(loaded)} 份，题集 {len(items)} 题，纳入 {len(rows)} 题")
    print("仅测标注词全覆盖，多轮仅使用末问，未评估语义正确性。")
    for key in ("indexed", "doc_hit5", "top3", "top5"):
        print(f"{key} {sum(r[key] for r in rows)}/{len(rows)}")
    print("解析文本未覆盖全部标注词", [r["id"] for r in rows if not r["indexed"]])
    print("解析已覆盖但 Top-5 未覆盖", [r["id"] for r in rows if r["indexed"] and not r["top5"]])


if __name__ == "__main__":
    main()
