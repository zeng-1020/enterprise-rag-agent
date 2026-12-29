"""混合检索：向量召回 + BM25 召回 + RRF 融合 + Rerank 精排。

流程：
1. 向量检索（余弦相似度）召回 ``VECTOR_TOP_K`` 条，擅长语义匹配；
2. BM25 检索召回 ``BM25_TOP_K`` 条，擅长专有名词、编号、精确关键词；
3. 两路结果用 RRF（倒数排名融合）合并，避免单一分数尺度不可比；
4. 若配置了 Rerank 服务，对融合后的子块重新打分；
   未配置或未能返回足够的父块时，使用 RRF 顺序。
5. 按排名为每个父块保留一个命中的子块，最多返回 ``FINAL_TOP_K`` 条。

本模块是纯同步实现，调用方（Agent 节点）通过 ``asyncio.to_thread``
卸载到线程池，避免 Embedding / Qdrant / Rerank 的网络等待阻塞事件循环。
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any

from app.config import settings
from app.core.rerank import get_rerank_client
from app.core.retriever import get_retriever

logger = logging.getLogger(__name__)

__all__ = ["RetrievalUnavailable", "hybrid_search", "parent_context_text", "rank_parent_chunks", "rrf_fuse"]

# 独立且有上限的工作池，避免父任务和它等待的子任务挤占同一个线程池。
_keyword_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-bm25")


class RetrievalUnavailable(RuntimeError):
    """检索服务故障导致无法确认是否存在资料。"""


def hybrid_search(
    query: str,
    dept_id: str,
    top_k: int | None = None,
    *,
    stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """执行一次混合检索。

    Args:
        query: 检索查询（已补全/重写后的查询）。
        dept_id: 部门 ID，作为强制租户过滤条件。
        top_k: 最终返回条数；为空时使用 ``FINAL_TOP_K``。
        stats: 可选的本次检索统计，仅记录耗时、计数与降级路径。

    Returns:
        按相关性排序的代表子块 payload 列表，``score`` 为 Rerank 分数
        （未启用精排时为 RRF 分数），最多 ``top_k`` 条。
    """
    started = time.perf_counter()
    try:
        retriever = get_retriever()
    except Exception as exc:
        raise RetrievalUnavailable("检索器初始化失败") from exc

    def recall(route: str) -> tuple[list[dict[str, Any]], float, bool]:
        begin = time.perf_counter()
        try:
            if route == "vector":
                rows = retriever.search(query=query, dept_id=dept_id, top_k=settings.vector_top_k)
            else:
                rows = retriever.bm25_search(query=query, dept_id=dept_id, top_k=settings.bm25_top_k)
            return rows, round((time.perf_counter() - begin) * 1000, 1), True
        except Exception:
            logger.exception("检索分支失败：route=%s, dept_id=%s", route, dept_id)
            return [], round((time.perf_counter() - begin) * 1000, 1), False

    # 两路各自读到有效数据，仍可能分处一次发布的前后。只重读一次，
    # 在视图稳定前不融合、不发给精排或生成，持续变化时明确告知检索不可用。
    vector_ms = bm25_ms = 0.0
    for refresh_count in range(2):
        revision = retriever.view_revision(dept_id)
        keyword_job = _keyword_pool.submit(copy_context().run, recall, "bm25")
        vector_results, vector_elapsed, vector_ok = recall("vector")
        bm25_results, bm25_elapsed, bm25_ok = keyword_job.result()
        vector_ms += vector_elapsed
        bm25_ms += bm25_elapsed
        if revision == retriever.view_revision(dept_id):
            break
        logger.info("并行召回期间部门资料发生变更，丢弃候选：dept_id=%s", dept_id)
    else:
        raise RetrievalUnavailable("资料正在持续更新，请稍后重试")
    failed = [name for name, ok in (("vector", vector_ok), ("bm25", bm25_ok)) if not ok]
    if failed and not vector_results and not bm25_results:
        raise RetrievalUnavailable("检索分支不可用且没有可用候选")

    ranking_started = time.perf_counter()
    fused = rrf_fuse(
        [vector_results, bm25_results],
        k=settings.rrf_k,
    )
    limit = top_k if top_k and top_k > 0 else settings.final_top_k
    results = rank_parent_chunks(query, fused, limit)
    if stats is not None:
        rerank = "skipped"
        if results and "rerank_score" in results[0]:
            rerank = "used"
        elif fused:
            rerank = "fallback" if get_rerank_client().enabled else "disabled"
        stats.update(
            vector_hits=len(vector_results), bm25_hits=len(bm25_results),
            fused_hits=len(fused), selected=len(results), failed_routes=failed, rerank=rerank,
            vector_ms=round(vector_ms, 1), bm25_ms=round(bm25_ms, 1),
            refresh_count=refresh_count,
            ranking_ms=round((time.perf_counter() - ranking_started) * 1000, 1),
            total_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    logger.info(
        "混合检索完成：dept_id=%s, 向量=%d, BM25=%d, 融合=%d, 返回父块=%d, 精排=%s",
        dept_id,
        len(vector_results),
        len(bm25_results),
        len(fused),
        len(results),
        bool(results and "rerank_score" in results[0]),
    )
    return results


def rank_parent_chunks(
    query: str,
    fused: list[dict[str, Any]],
    top_k: int,
    *,
    use_rerank: bool = True,
) -> list[dict[str, Any]]:
    """按子块相关性排序后选出互不重复的父块代表，保留子块的原始证据。"""
    if top_k <= 0:
        return []

    parents = {_parent_key(chunk) for chunk in fused}
    target = min(top_k, len(parents))
    if not target:
        return []

    if use_rerank:
        reranker = get_rerank_client()
        if reranker.enabled:
            documents = [chunk["text"] for chunk in fused]
            # 给同一父块的其他子块预留名额，确保精排截断后仍能选满不同父块。
            ranked = reranker.rerank(
                query, documents, top_n=target + len(fused) - len(parents)
            )
            if ranked:
                rescored = []
                for index, score in ranked:
                    rounded = round(score, 6)
                    rescored.append(
                        dict(fused[index], score=rounded, rerank_score=rounded)
                    )
                selected = _select_parent_representatives(rescored, target)
                if len(selected) == target:
                    return selected

    return _select_parent_representatives(fused, target)


def parent_context_text(chunk: dict[str, Any]) -> str:
    """提取父块文本，兼容只保存子块文本的历史记录。"""
    parent_text = chunk.get("parent_text")
    if isinstance(parent_text, str) and parent_text.strip():
        return parent_text
    child_text = chunk.get("text")
    return child_text if isinstance(child_text, str) else ""


def _parent_key(chunk: dict[str, Any]) -> tuple[Any, ...]:
    parent_id = chunk.get("parent_id")
    has_parent_id = isinstance(parent_id, str) and bool(parent_id.strip())
    return (
        chunk.get("dept_id"),
        chunk.get("doc_id"),
        has_parent_id,
        parent_id if has_parent_id else parent_context_text(chunk),
    )


def _select_parent_representatives(
    ranked: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for chunk in ranked:
        key = _parent_key(chunk)
        if key in seen:
            continue
        selected.append(chunk)
        seen.add(key)
        if len(selected) == top_k:
            break
    return selected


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

    分块身份由部门、文档、父块和子块文本组成。
    每路中重复子块只在首次出现时贡献一次排名，跨路命中时正常累加。
    """
    if k <= 0:
        raise ValueError("RRF 的 k 必须大于 0")

    scores: dict[tuple[Any, ...], float] = {}
    first_seen: dict[tuple[Any, ...], dict[str, Any]] = {}

    for results in result_lists:
        seen: set[tuple[Any, ...]] = set()
        for chunk in results:
            if not isinstance(chunk, dict):
                continue
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            key = (*_parent_key(chunk), text)
            if key in seen:
                continue
            seen.add(key)
            first_seen.setdefault(key, chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + len(seen))

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    fused: list[dict[str, Any]] = []
    for key, score in ordered:
        item = dict(first_seen[key])
        item["rrf_score"] = round(score, 6)
        item["score"] = round(score, 6)
        fused.append(item)

    return fused
