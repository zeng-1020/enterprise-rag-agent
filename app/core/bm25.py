"""BM25 关键词检索索引。

用途：与向量检索组成混合检索（Hybrid Search），弥补向量模型对
专有名词、编号、精确关键词不敏感的问题。

实现要点：
- 使用 ``rank_bm25.BM25Okapi`` 打分，k1=1.5、b=0.75；
- 中文按字符二元组（bigram）切分，英文/数字按连续词切分，
  不依赖额外的中文分词词典，避免引入 jieba 之类的重依赖；
- 索引按 ``dept_id`` 懒加载，仅包含 ``is_active=True`` 的当前版本分块；
- 索引常驻内存，由检索器在文档写入/删除/迁移时整体失效重建。

限制：
- 索引是进程内数据，多 worker 部署时各进程各自缓存，文档变更最多在
  本进程内即时可见；跨进程需要外部搜索引擎（如 Elasticsearch / OpenSearch）
  或 Qdrant 稀疏向量方案。当前项目按单实例部署（SQLite 检查点）设计。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# 中文连续片段：U+4E00 - U+9FFF（常用汉字）
_CJK_RUN_RE = re.compile(r"[一-鿿]+")
# 英文/数字连续片段：保留编号、型号等精确关键词
_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+")

# 单条文本参与分词的字符上限，防止超长块拖慢索引构建
MAX_TEXT_CHARS = 4000

# BM25 参数：k1 控制词频饱和，b 控制文档长度归一化强度
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """把文本切分为 BM25 词项。

    规则：
    - 英文/数字：转小写后按连续片段切分；
    - 中文：按字符二元组切分（单字片段保留单字）；
    - 标点、空白不产生词项。

    示例：``"年假有几天？"`` -> ``["年假", "假有", "有几", "几天"]``。
    """
    if not text:
        return []

    lowered = text[:MAX_TEXT_CHARS].lower()
    tokens: list[str] = _ASCII_WORD_RE.findall(lowered)

    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))

    return tokens


class BM25Index:
    """一次性构建、只读查询的 BM25 索引。

    Args:
        chunks: 分块 payload 列表，每条必须包含非空的 ``text`` 字段。
            其余字段原样保留，检索命中后随结果一起返回。

    Notes:
        构建时过滤掉分词为空的块；没有有效文本时索引为空，
        ``search`` 直接返回空列表。
    """

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        pairs: list[tuple[dict[str, Any], list[str]]] = []
        for chunk in chunks:
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            tokens = tokenize(text)
            if tokens:
                pairs.append((chunk, tokens))

        self._chunks: list[dict[str, Any]] = [chunk for chunk, _ in pairs]
        self._bm25: BM25Okapi | None = None

        if pairs:
            try:
                self._bm25 = BM25Okapi(
                    [tokens for _, tokens in pairs],
                    k1=BM25_K1,
                    b=BM25_B,
                )
            except Exception:
                # 索引构建失败不应阻断问答：降级为“无 BM25 结果”
                logger.exception(
                    "BM25 索引构建失败，本次混合检索将只使用向量结果"
                )
                self._chunks = []
        else:
            logger.info("BM25 索引为空：该部门没有可分词的有效分块")

        logger.info("BM25 索引构建完成：有效分块=%d", len(self._chunks))

    @property
    def size(self) -> int:
        """索引中的有效分块数量。"""
        return len(self._chunks)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """按 BM25 分数返回最相关的分块。

        Args:
            query: 查询文本。
            top_k: 返回条数上限。

        Returns:
            分块 payload 的浅拷贝列表，额外附带 ``score``（BM25 分数），
            按分数降序排列；无命中时返回空列表。
        """
        if self._bm25 is None or not self._chunks:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        try:
            scores = self._bm25.get_scores(tokens)
        except Exception:
            logger.exception("BM25 打分失败，返回空结果")
            return []

        ranked = sorted(
            range(len(self._chunks)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for index in ranked:
            if len(results) >= top_k:
                break
            score = float(scores[index])
            # BM25 分数为 0 表示没有任何词项命中，后续只会更低
            if score <= 0.0:
                break
            payload = dict(self._chunks[index])
            payload["score"] = round(score, 6)
            results.append(payload)

        return results
