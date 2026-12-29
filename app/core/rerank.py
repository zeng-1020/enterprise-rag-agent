"""云端 Rerank 精排客户端。

混合检索（向量 + BM25 + RRF）只负责“召回”，Rerank 负责“精排”：
把候选分块与查询一起送入重排模型，按相关性重新打分并截取 TopN，
可以显著改善 RRF 融合后顺序不准的问题。

接口约定：
- 兼容返回 ``{"results": [{"index": 0, "relevance_score": 0.98}, ...]}``
  的服务，例如 SiliconFlow、Jina AI、Cohere v2；
- 请求地址为 ``{RERANK_BASE_URL}/rerank``；若配置的地址本身已以
  ``/rerank`` 结尾，则直接使用；
- 未配置 ``RERANK_API_KEY`` 时客户端自动禁用，调用方回退到 RRF 排序；
- 网络错误、超时、响应格式异常均**降级**为“不精排”，绝不让整轮问答失败。
"""

from __future__ import annotations

import logging
import threading
import time
from functools import lru_cache
from math import isfinite
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# 单条文本送入重排模型的字符上限，控制请求体大小与费用
MAX_DOCUMENT_CHARS = 4000

__all__ = ["RerankClient", "get_rerank_client"]


class RerankClient:
    """基于 HTTP 的重排客户端。

    Args:
        api_key: 服务密钥；为空表示禁用。
        base_url: 服务根地址，例如 ``https://api.siliconflow.cn/v1``。
        model: 重排模型名称。
        timeout: 单次请求超时（秒）。
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 20.0,
    ) -> None:
        self._api_key = api_key.strip()
        self._base_url = base_url.strip()
        self._model = model
        self._timeout = timeout
        self._http: httpx.Client | None = None
        self._http_lock = threading.Lock()

        base = self._base_url.rstrip("/")
        self._url = base if base.endswith("/rerank") else f"{base}/rerank"

    @property
    def enabled(self) -> bool:
        """是否具备调用条件（密钥与地址均非空）。"""
        return bool(self._api_key and self._base_url)

    def _transport(self) -> httpx.Client:
        """按需创建线程共享的连接池，实际请求不持锁。"""
        with self._http_lock:
            if self._http is None:
                self._http = httpx.Client()
            return self._http

    def close(self) -> None:
        """应用关闭时释放连接，再次启动可按需重建。"""
        with self._http_lock:
            if self._http is not None:
                self._http.close()
                self._http = None

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[tuple[int, float]] | None:
        """对候选文档重新打分。

        Args:
            query: 用户查询。
            documents: 候选文档文本，顺序与调用方列表一致。
            top_n: 返回条数上限。

        Returns:
            ``[(原始下标, 相关性分数), ...]``，按分数降序；
            禁用、请求失败或响应异常时返回 ``None``，由调用方回退。
        """
        if not self.enabled or not documents or top_n <= 0:
            return None

        payload = {
            "model": self._model,
            "query": query,
            "documents": [text[:MAX_DOCUMENT_CHARS] for text in documents],
            "top_n": min(top_n, len(documents)),
        }

        started = time.perf_counter()
        try:
            response = self._transport().post(
                self._url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            body = response.json()
        except Exception as exc:  # noqa: BLE001 - 任何异常都降级为不精排
            logger.warning(
                "Rerank 调用失败，回退到 RRF 排序：model=%s, error=%s",
                self._model,
                type(exc).__name__,
            )
            return None

        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list):
            logger.warning("Rerank 响应缺少 results 字段，回退到 RRF 排序")
            return None

        ranked: list[tuple[int, float]] = []
        seen: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            score = item.get("relevance_score", item.get("score"))
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index in seen
                or not 0 <= index < len(documents)
            ):
                continue
            try:
                value = float(score)
            except (TypeError, ValueError):
                continue
            if not isfinite(value):
                continue
            seen.add(index)
            ranked.append((index, value))

        ranked.sort(key=lambda pair: pair[1], reverse=True)
        ranked = ranked[:top_n]

        logger.info(
            "Rerank 完成：model=%s, 候选=%d, 返回=%d, 耗时=%.2fs",
            self._model,
            len(documents),
            len(ranked),
            time.perf_counter() - started,
        )
        return ranked


@lru_cache(maxsize=1)
def get_rerank_client() -> RerankClient:
    """获取重排客户端单例（配置在进程内只解析一次）。"""
    api_key = (
        settings.rerank_api_key.get_secret_value()
        if settings.rerank_api_key
        else ""
    )
    client = RerankClient(
        api_key=api_key,
        base_url=settings.rerank_base_url,
        model=settings.rerank_model,
        timeout=settings.rerank_timeout,
    )
    if not client.enabled:
        logger.info("未配置 RERANK_API_KEY，Rerank 精排已禁用（使用 RRF 排序）")
    else:
        logger.info(
            "Rerank 精排已启用：model=%s",
            settings.rerank_model,
        )
    return client
