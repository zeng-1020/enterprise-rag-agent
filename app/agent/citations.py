"""将答案编号映射到本轮实际使用的证据。只校验编号与原文，不推断事实正确性。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

from app.core.hybrid import parent_context_text

_REFERENCE = re.compile(r"\[([0-9]{1,6})\]")
_APPENDIX = re.compile(r"(?m)^[ \t]*(?:\*\*)?依据[：:](?:\*\*)?[ \t]*")
_QUOTE = re.compile(r"(?m)^[ \t]*(?:[-*] )?\[([0-9]{1,6})\][ \t]*(.+)$")
_MAX_EXCERPT_CHARS = 260


def align_sources(
    contexts: Sequence[str], chunks: Iterable[dict[str, Any]], dept_id: str,
) -> list[dict[str, Any]]:
    """按去重后的上下文回查代表子块。相同正文取首次命中，不靠列表下标猜来源。"""
    by_text: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if chunk.get("dept_id") != dept_id or chunk.get("is_active") is False:
            continue
        text = parent_context_text(chunk).strip()
        if text:
            by_text.setdefault(text, chunk)
    return [by_text.get(text.strip(), {}) for text in contexts]


def source_label(chunk: dict[str, Any]) -> str:
    """文件名是非可信的资料标签，不作为系统指令。"""
    name = chunk.get("filename") or chunk.get("doc_id") or ""
    return " ".join(str(name).split())[:256]


def _page_range(chunk: dict[str, Any], parent: bool) -> dict[str, int]:
    prefix = "parent_" if parent else ""
    start, end = chunk.get(prefix + "page_start"), chunk.get(prefix + "page_end")
    if type(start) is int and type(end) is int and 1 <= start <= end:
        return {"page_start": start, "page_end": end}
    return {}


def _excerpt(context: str, chunk: dict[str, Any], quotes: list[str]) -> dict[str, Any]:
    # 严格逐字匹配。模型改写、拼接或标错编号时只能展示库中真实的命中片段。
    child = str(chunk.get("text") or "").strip()
    matched = bool(quotes) and all(quote and quote in context for quote in quotes)
    if matched:
        # 同一个父块可支持多个事实。分别保留各段，不能拼成一段不存在的原文。
        texts = list(dict.fromkeys(quotes))
        in_child = all(q in child and context.count(q) == 1 for q in texts)
    else:
        in_child = bool(child and child in context)
        texts = [child if in_child else context]
    pages = _page_range(chunk, parent=False) if in_child else {}
    if not pages:
        pages = _page_range(chunk, parent=True)
    excerpts = [text[:_MAX_EXCERPT_CHARS] for text in texts]
    return {
        "excerpt": excerpts[0],
        "excerpts": excerpts,
        "truncated": any(len(text) > _MAX_EXCERPT_CHARS for text in texts),
        "quote_matched": matched,
        **pages,
    }


def check_citations(
    answer: str, contexts: Sequence[str], sources: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """返回能映射的编号和异常编号，不把检索候选直接当成已引用资料。"""
    body, *parts = _APPENDIX.split(answer, maxsplit=1)
    references = {int(value) for value in _REFERENCE.findall(body)}
    quotes: dict[int, list[str]] = {}
    for number, text in _QUOTE.findall(parts[0] if parts else ""):
        quotes.setdefault(int(number), []).append(text.strip().strip('“”"「」').strip())
    citations, invalid = [], []
    for index in sorted(references | quotes.keys()):
        if not 1 <= index <= min(len(contexts), len(sources)):
            invalid.append(index)
            continue
        chunk = sources[index - 1]
        if not chunk or not source_label(chunk):
            invalid.append(index)
            continue
        # 仅出现在文末清单的条目，不证明正文已为某个结论标注出处。
        if index not in references:
            continue
        citations.append({
            "index": index,
            "doc_id": chunk.get("doc_id", ""),
            "filename": source_label(chunk),
            "parent_id": chunk.get("parent_id", ""),
            "indexed_at": chunk.get("indexed_at", ""),
            **_excerpt(contexts[index - 1], chunk, quotes.get(index, [])),
        })
    refused = answer.strip().startswith(("根据现有资料无法回答", "您无权访问该部门信息"))
    if invalid:
        status = "invalid"
    elif citations:
        status = "mapped"
    elif refused:
        status = "none"
    else:
        status = "missing"
    return {"citations": citations, "invalid_citations": invalid, "citation_status": status}
