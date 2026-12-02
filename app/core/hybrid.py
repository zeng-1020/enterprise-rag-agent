"""混合检索：向量召回 + BM25 召回 + RRF 融合 + Rerank 精排。

流程：
1. 向量检索（余弦相似度）召回 ``VECTOR_TOP_K`` 条，擅长语义匹配；
2. BM25 检索召回 ``BM25_TOP_K`` 条，擅长专有名词、编号、精确关键词；
3. 两路结果用 RRF（倒数排名融合）合并，避免单一分数尺度不可比；
4. 若配置了 Rerank 服务，对融合后的候选重新打分并保留 ``FINAL_TOP_K`` 条；
   未配置或调用失败时，直接保留 RRF 顺序。

本模块是纯同步实现，调用方（Agent 节点）通过 ``asyncio.to_thread``
卸载到线程池，避免 Embedding / Qdrant / Rerank 的网络等待阻塞事件循环。
"""

from __future__ import annotations

import logging
from typing import Any

from app.config import settings
from app.core.rerank import get_rerank_client
from app.core.retriever import get_retriever

logger = logging.getLogger(__name__)

__all__ = ["hybrid_search", "rrf_fuse"]


def hybrid_search(
    query: str,
    dept_id: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """执行一次混合检索。

    Args:
        query: 检索查询（已补全/重写后的查询）。
        dept_id: 部门 ID，作为强制租户过滤条件。
        top_k: 最终返回条数；为空时使用 ``FINAL_TOP_K``。

    Returns:
        按相关性排序的分块 payload 列表，``score`` 为 Rerank 分数
        （未启用精排时为 RRF 分数），最多 ``top_k`` 条。
    """
    retriever = get_retriever()

    vector_results: list[dict[str, Any]] = []
    try:
        vector_results = retriever.search(
            query=query,
            dept_id=dept_id,
            top_k=settings.vector_top_k,
        )
    except Exception:
        # 向量链路失败（如 Embedding 服务不可用）时仍保留 BM25 结果，
        # 让关键词检索兜底，而不是整轮问答直接报错。
        logger.exception("向量检索失败，本次将仅使用 BM25 结果：dept_id=%s", dept_id)

    bm25_results: list[dict[str, Any]] = []
    try:
        bm25_results = retriever.bm25_search(
            query=query,
            dept_id=dept_id,
            top_k=settings.bm25_top_k,
        )
    except Exception:
        logger.exception("BM25 检索失败，本次将仅使用向量结果：dept_id=%s", dept_id)

    fused = rrf_fuse(
        [vector_results, bm25_results],
        k=settings.rrf_k,
    )
    if not fused:
        logger.info("混合检索无召回：dept_id=%s, query=%s", dept_id, query)
        return []

    limit = top_k if top_k and top_k > 0 else settings.final_top_k

    reranker = get_rerank_client()
    if reranker.enabled:
        documents = [
            chunk.get("text")
            if isinstance(chunk.get("text"), str)
            else ""
            for chunk in fused
        ]
        ranked = reranker.rerank(query, documents, top_n=limit)
        if ranked:
            results: list[dict[str, Any]] = []
            for index, score in ranked:
                item = dict(fused[index])
                item["rrf_score"] = item.get("score")
                item["rerank_score"] = round(score, 6)
                item["score"] = round(score, 6)
                results.append(item)

            logger.info(
                "混合检索完成：dept_id=%s, 向量=%d, BM25=%d, 融合=%d, "
                "精排=%d, 返回=%d",
                dept_id,
                len(vector_results),
                len(bm25_results),
                len(fused),
                len(ranked),
                len(results),
            )
            return results

    logger.info(
        "混合检索完成（未精排）：dept_id=%s, 向量=%d, BM25=%d, 融合=%d, 返回=%d",
        dept_id,
        len(vector_results),
        len(bm25_results),
        len(fused),
        min(limit, len(fused)),
    )
    return fused[:limit]


def rrf_fuse(
    result_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """用 RRF（Reciprocal Rank Fusion）融合多路检索结果。

    Args:
        result_lists: 多路召回结果，每路已按相关性降序排列。
        k: RRF 平滑常数，默认 60。

    Returns:
        去重后的分块列表，按融合分数降序；``score`` / ``rrf_score``
        为融合分数。同一条分块出现在多路结果中时分数累加。

    说明：
        分块身份使用 ``(dept_id, doc_id, parent_id, text)`` 判定；
        同一父块内文本完全相同的重复子块会合并为一条。
    """
    if k <= 0:
        raise ValueError("RRF 的 k 必须大于 0")

    scores: dict[tuple[Any, ...], float] = {}
    first_seen: dict[tuple[Any, ...], dict[str, Any]] = {}

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            if not isinstance(chunk, dict):
                continue
            key = _chunk_key(chunk)
            first_seen.setdefault(key, chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    fused: list[dict[str, Any]] = []
    for key, score in ordered:
        item = dict(first_seen[key])
        item["rrf_score"] = round(score, 6)
        item["score"] = round(score, 6)
        fused.append(item)

    return fused


def _chunk_key(chunk: dict[str, Any]) -> tuple[Any, ...]:
    """构造分块的去重键。"""
    text = chunk.get("text")
    return (
        chunk.get("dept_id"),
        chunk.get("doc_id"),
        chunk.get("parent_id"),
        text if isinstance(text, str) else "",
    )
