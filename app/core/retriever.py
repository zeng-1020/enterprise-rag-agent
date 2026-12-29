"""基于 Qdrant 的多租户向量检索器。

多租户隔离策略：
- 所有部门共用同一个 Collection；
- 每个数据点的 payload 中写入 ``dept_id``（统一小写，避免大小写被当成不同租户）；
- 检索时必须通过 Qdrant Filter 强制匹配 ``dept_id``，从查询层面阻止跨部门数据泄露；
- 为 ``dept_id`` 建立 keyword 载荷索引，保证过滤查询的性能。

文档版本控制策略（软删除）：
- 同一文档的多个版本共用稳定的 ``doc_id``；
- 入库指纹和分块数量均与当前有效版本一致时直接返回“未修改”；
- 分批暂存独立新点，确认写入后切换版本，失败时尝试恢复旧版本。
- 检索默认只返回 ``is_active=True`` 的点，旧版本数据仍保留在库中，便于审计或回滚。

注意：
- 本模块通过元数据进行逻辑隔离，使用进程内锁协调文档更新；
- 若某个部门的数据量或合规要求极高，可扩展为“独立 Collection”物理隔离方案。
"""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    UpdateStatus,
    VectorParams,
)

from app.config import settings
from app.core.bm25 import BM25Index
from app.core.embedding import CloudEmbeddingService, get_embedding_service
from app.core.tenant import normalize_dept_id
from app.models.rag import DocumentUpsertResult

logger = logging.getLogger(__name__)

# 云端 Embedding 模型输出维度。必须与 EMBEDDING_DIM 保持一致。
DEFAULT_VECTOR_SIZE = 1024

# 单次 upsert 的最大点数，避免请求体过大
UPSERT_BATCH_SIZE = 128

# 单次检索允许返回的最大条数，防止恶意大 top_k 拖垮服务
MAX_TOP_K = 100

# 部门聚合（facet）单次最多返回的取值数量
MAX_DEPARTMENT_FACETS = 1000

# 文档管理：单次最多返回的文档数量
MAX_DOCUMENT_LIST_ITEMS = 1000

# 文档管理：一次请求最多扫描的向量点数量。
# 文档列表需要聚合分块数，无法只靠 facet 得到，这里设置上限避免超大集合拖垮接口。
MAX_DOCUMENT_SCAN_POINTS = 100_000

# 文档迁移：单份文档最多允许迁移的分块数量。
# 迁移需要把向量读回客户端重写点 ID，超大文档应改用异步任务处理。
MAX_MOVE_POINTS = 10_000

# 文档管理：遍历 Qdrant 时的分页大小
DOCUMENT_SCAN_PAGE_SIZE = 256

# BM25 索引：单个部门最多加载的分块数，防止超大部门拖垮内存与构建时间
MAX_BM25_DOCUMENTS = 20_000

# payload 中用于多租户过滤的字段名
DEPT_ID_FIELD = "dept_id"

# payload 中用于版本控制的字段名
DOC_ID_FIELD = "doc_id"        # 文档稳定标识，同一文档的多个版本共用
DOC_HASH_FIELD = "doc_hash"    # 文档内容哈希，用于判断内容是否变化
IS_ACTIVE_FIELD = "is_active"  # 是否为当前有效版本；旧版本软删除时置为 False

# payload 中用于展示的字段名
FILENAME_FIELD = "filename"    # 原始文件名；历史数据可能没有该字段
INDEXED_AT_FIELD = "indexed_at"  # 最近一次入库时间（UTC ISO 8601）


# 进程内固定数量的锁，不随文档数增长。迁移按槽号升序获取两边的锁。
_WRITE_LOCKS = [threading.Lock() for _ in range(256)]
# 只在部门版本切换和读取时使用，不包含 Embedding 及批量暂存。
_VIEW_LOCKS = [threading.RLock() for _ in range(128)]


@contextmanager
def _lock_keys(locks: list, *keys: object) -> Iterator[None]:
    slots = sorted({hash(key) % len(locks) for key in keys})
    with ExitStack() as stack:
        for slot in slots:
            stack.enter_context(locks[slot])
        yield


class DocumentNotFoundError(LookupError):
    """按 ``dept_id + doc_id`` 找不到有效文档。"""


class DocumentConflictError(ValueError):
    """目标部门已存在同一 ``doc_id`` 的有效文档，不能直接迁移。"""


class QdrantRetriever:
    """Qdrant 多租户向量检索器。

    Args:
        url: Qdrant 服务地址，默认读取 ``QDRANT_URL``（本地为 http://localhost:6333）。
        collection_name: 集合名，默认 ``{QDRANT_COLLECTION_PREFIX}_chunks``。
        vector_size: 向量维度，默认读取 ``EMBEDDING_DIM``（当前为 1024）。
        client: 可注入的 Qdrant 客户端，便于测试；为空时自动创建。
        embedding_service: 可注入的 Embedding 服务，便于测试；为空时使用全局单例。

    Raises:
        ValueError: 向量维度配置不一致，或集合已存在但维度与配置不符。
    """

    def __init__(
        self,
        *,
        url: str | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
        client: QdrantClient | None = None,
        embedding_service: CloudEmbeddingService | None = None,
    ) -> None:
        # 维度优先使用显式参数，否则跟随全局配置，确保与 Embedding 模型一致
        self._vector_size = vector_size or settings.embedding_dim
        if self._vector_size <= 0:
            raise ValueError("vector_size 必须大于 0")
        if self._vector_size != settings.embedding_dim:
            raise ValueError(
                f"vector_size={self._vector_size} 与 EMBEDDING_DIM="
                f"{settings.embedding_dim} 不一致；两者必须相同，"
                "否则写入和检索都会因向量维度不匹配而失败"
            )

        self._collection_name = (
            collection_name or f"{settings.qdrant_collection_prefix}_chunks"
        )
        self._embedding = embedding_service or get_embedding_service()

        # 允许注入客户端，方便单元测试；生产环境自动连接本地/远程 Qdrant
        if client is not None:
            self._client = client
        else:
            api_key = (
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key
                else None
            )
            self._client = QdrantClient(
                url=url or settings.qdrant_url,
                api_key=api_key or None,
                timeout=settings.qdrant_timeout,
                prefer_grpc=settings.qdrant_prefer_grpc,
            )

        # 单进程内按部门缓存，写入、删除及迁移时仅失效受影响部门。
        self._bm25_cache: dict[str, BM25Index] = {}
        self._view_revisions: dict[str, int] = {}

        # 初始化阶段完成集合创建、维度校验和过滤字段索引
        try:
            self._ensure_collection()
        except Exception:
            logger.exception(
                "Qdrant 初始化失败：collection=%s, url=%s",
                self._collection_name,
                url or settings.qdrant_url,
            )
            raise

    # ------------------------------------------------------------------
    # 初始化相关
    # ------------------------------------------------------------------
    def _ensure_collection(self) -> None:
        """确保集合存在，并建立 dept_id 载荷索引。"""
        if not self._client.collection_exists(self._collection_name):
            try:
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=self._vector_size,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(
                    "已创建 Qdrant 集合：%s（维度=%d, 距离=COSINE）",
                    self._collection_name,
                    self._vector_size,
                )
            except Exception:
                # 并发初始化时可能已被其他实例创建，确认存在即可继续
                if not self._client.collection_exists(self._collection_name):
                    raise
        else:
            self._check_existing_vector_size()

        self._ensure_payload_indexes()

    def _check_existing_vector_size(self) -> None:
        """校验已存在集合的向量维度，避免配置漂移导致运行期才报错。"""
        info = self._client.get_collection(self._collection_name)
        vectors_config = info.config.params.vectors
        existing_size = getattr(vectors_config, "size", None)
        if existing_size is not None and existing_size != self._vector_size:
            raise ValueError(
                f"集合 {self._collection_name} 已存在且向量维度为 {existing_size}，"
                f"与当前配置 {self._vector_size} 不一致。"
                "请改用新的集合名，或删除旧集合后重新入库。"
            )

    def _ensure_payload_indexes(self) -> None:
        """为多租户过滤和版本控制字段建立载荷索引。

        索引已存在时不同 Qdrant 版本的行为不完全一致，
        因此这里降级为告警：即使索引创建失败，过滤语义仍然正确，只是性能可能下降。
        """
        indexes = {
            DEPT_ID_FIELD: PayloadSchemaType.KEYWORD,
            DOC_ID_FIELD: PayloadSchemaType.KEYWORD,
            DOC_HASH_FIELD: PayloadSchemaType.KEYWORD,
            IS_ACTIVE_FIELD: PayloadSchemaType.BOOL,
        }

        for field_name, field_schema in indexes.items():
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception as exc:  # noqa: BLE001 - 索引已存在等情况不应阻断启动
                logger.warning(
                    "%s 载荷索引创建跳过（若已存在可忽略）：%s", field_name, exc
                )

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def add_documents(
        self,
        docs: list[dict],
        *,
        doc_id: str | None = None,
        doc_hash: str | None = None,
        filename: str | None = None,
    ) -> DocumentUpsertResult:
        """将子块写入 Qdrant，并完成文档版本控制（软删除旧版本）。

        Args:
            docs: 子块字典列表，通常来自 ``chunking.process_document``。
                每条必须包含 ``dept_id``、``text``、``parent_id``、``parent_text``；
                也可在每条中携带相同的 ``doc_id``。
            doc_id: 文档稳定标识（如文件名、业务主键或文档 UUID）。
                同一文档的多个版本必须使用同一个 ``doc_id``；
                未显式传入时读取 ``docs`` 中统一的 ``doc_id``。
            doc_hash: 入库版本指纹，上传接口传入 ingest_hash。
                未传入时基于子块内容自动计算。
            filename: 上传时的原始文件名，写入 payload 供文档管理页展示；
                历史数据没有该字段时，展示层会回退到 ``doc_id``。

        Returns:
            版本控制结果，状态为 ``created`` / ``updated`` / ``unchanged``。

        Raises:
            TypeError: docs 或其中元素类型错误。
            ValueError: 必填字段缺失、doc_id 缺失或冲突、跨部门混传。
            EmbeddingServiceError: 向量化失败。

        说明：
            - 哈希与有效点数均匹配时不会重复写入，返回 ``unchanged``，
              调用方可直接使用 ``result.message`` 提示用户“未修改”；
            - 单进程内按部门和文档串行写入。暂存批次不可检索，全部成功后再发布。
        """
        if not isinstance(docs, list):
            raise TypeError(f"docs 必须是列表，实际类型：{type(docs).__name__}")
        if not docs:
            raise ValueError("docs 不能为空")

        normalized_doc_id = self._resolve_doc_id(docs, doc_id)
        normalized_hash = self._resolve_doc_hash(docs, doc_hash)

        # 1. 先完成全部字段校验和 payload 组装，避免向量化后才发现参数错误
        texts, payloads = self._prepare_points(
            docs, normalized_doc_id, normalized_hash, filename
        )

        dept_ids = {payload[DEPT_ID_FIELD] for payload in payloads}
        if len(dept_ids) != 1:
            raise ValueError(
                "同一文档的 dept_id 必须一致；跨部门文档请分多次上传"
            )
        normalized_dept_id = next(iter(dept_ids))

        with _lock_keys(_WRITE_LOCKS, (normalized_dept_id, normalized_doc_id)):
            old_ids, hashes = self._active_snapshot(normalized_dept_id, normalized_doc_id)
            if hashes == {normalized_hash} and len(old_ids) == len(docs):
                return DocumentUpsertResult(
                    doc_id=normalized_doc_id, doc_hash=normalized_hash, status="unchanged",
                    written_points=0, deactivated_points=0,
                )

            vectors = self._embedding.embed_texts(texts)
            if len(vectors) != len(texts):
                raise RuntimeError("Embedding 返回数量与切块数量不一致")
            points = [
                PointStruct(id=str(uuid.uuid4()), vector=vec, payload=payload)
                for vec, payload in zip(vectors, payloads, strict=True)
            ]
            self._publish(points, old_ids, normalized_doc_id, normalized_dept_id)
            return DocumentUpsertResult(
                doc_id=normalized_doc_id, doc_hash=normalized_hash,
                status="updated" if old_ids else "created",
                written_points=len(points), deactivated_points=len(old_ids),
            )

    def _prepare_points(
        self,
        docs: list[dict],
        doc_id: str,
        doc_hash: str,
        filename: str | None = None,
    ) -> tuple[list[str], list[dict]]:
        """校验所有字段，暂存分块没有生效标记，避免半成品被检索。"""
        texts: list[str] = []
        payloads: list[dict] = []
        indexed_at = datetime.now(timezone.utc).isoformat()

        for index, doc in enumerate(docs):
            if not isinstance(doc, dict):
                raise TypeError(
                    f"第 {index} 条文档必须是字典，实际类型：{type(doc).__name__}"
                )

            dept_id = self._validate_dept_id(doc.get(DEPT_ID_FIELD), index)

            # 文档级 doc_id 必须与本次入库的 doc_id 一致，防止混入其他文档
            doc_level_id = doc.get(DOC_ID_FIELD)
            if doc_level_id is not None and doc_level_id != doc_id:
                raise ValueError(
                    f"第 {index} 条文档的 doc_id={doc_level_id!r} 与本次入库的 "
                    f"doc_id={doc_id!r} 不一致"
                )

            text = doc.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"第 {index} 条文档的 text 不能为空")

            parent_id = doc.get("parent_id")
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise ValueError(f"第 {index} 条文档的 parent_id 不能为空")

            parent_text = doc.get("parent_text")
            if not isinstance(parent_text, str) or not parent_text.strip():
                raise ValueError(f"第 {index} 条文档的 parent_text 不能为空")

            # payload 保留子块的全部字段，并补齐版本控制字段
            payload = dict(doc)
            payload[DEPT_ID_FIELD] = dept_id
            payload[DOC_ID_FIELD] = doc_id
            payload[DOC_HASH_FIELD] = doc_hash
            payload.pop(IS_ACTIVE_FIELD, None)
            payload[INDEXED_AT_FIELD] = indexed_at
            if filename:
                payload[FILENAME_FIELD] = filename

            payloads.append(payload)
            texts.append(text)

        return texts, payloads

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        dept_id: str,
        top_k: int = 10,
        is_active: bool = True,
        *,
        metadata_filter: Filter | None = None,
    ) -> list[dict]:
        """按部门隔离检索相似子块，默认只返回当前有效版本。

        Args:
            query: 用户查询文本。
            dept_id: 部门 ID，作为强制过滤条件，绝不跨部门检索。
            top_k: 返回条数，默认 10，最大 100。
            is_active: 版本过滤。
                - ``True``（默认）: 只检索 ``is_active=True`` 的当前有效版本；
                - ``False``: 只检索已软删除的历史版本，供审计/回溯使用。
            metadata_filter: 附加的元数据条件，在 Top-K 前生效。不能替换租户过滤。

        Returns:
            匹配的子块列表。每个元素包含该子块的原始 payload 字段，
            并额外附带 ``score`` 字段（余弦相似度，越大越相关）。

        Raises:
            ValueError: query / dept_id 为空，或 top_k 非法。
            TypeError: is_active 不是布尔值。
            EmbeddingServiceError: 查询向量化失败。
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")
        if not isinstance(is_active, bool):
            raise TypeError(
                f"is_active 必须是布尔值，实际类型：{type(is_active).__name__}"
            )

        normalized_dept_id = self._validate_dept_id(dept_id)
        effective_top_k = min(top_k, MAX_TOP_K)

        # 1. 查询向量化
        query_vector = self._embedding.embed_query(query.strip())

        # 2. 强制过滤：dept_id 精确匹配 + 版本有效性
        tenant_filter = Filter(
            must=[
                FieldCondition(
                    key=DEPT_ID_FIELD,
                    match=MatchValue(value=normalized_dept_id),
                ),
                FieldCondition(
                    key=IS_ACTIVE_FIELD,
                    match=MatchValue(value=is_active),
                ),
                *([metadata_filter] if metadata_filter is not None else []),
            ]
        )

        # 3. 向量检索
        with _lock_keys(_VIEW_LOCKS, normalized_dept_id):
            response = self._client.query_points(
                collection_name=self._collection_name,
                query=query_vector,
                query_filter=tenant_filter,
                limit=effective_top_k,
                with_payload=True,
                with_vectors=False,
            )

        results: list[dict] = []
        for point in response.points:
            payload = dict(point.payload or {})

            # 防御性二次校验：即使过滤条件被绕过，也绝不返回其他部门的数据
            if payload.get(DEPT_ID_FIELD) != normalized_dept_id:
                logger.error(
                    "检测到跨部门检索结果，已丢弃：point_id=%s, 期望=%s, 实际=%s",
                    point.id,
                    normalized_dept_id,
                    payload.get(DEPT_ID_FIELD),
                )
                continue

            # 防御性二次校验：版本状态必须与请求一致，避免返回已软删除的旧版本
            if payload.get(IS_ACTIVE_FIELD) != is_active:
                logger.error(
                    "检测到版本状态不符的检索结果，已丢弃：point_id=%s, "
                    "期望 is_active=%s, 实际=%s",
                    point.id,
                    is_active,
                    payload.get(IS_ACTIVE_FIELD),
                )
                continue

            payload["score"] = float(point.score)
            results.append(payload)

        logger.info(
            "向量检索完成：dept_id=%s, is_active=%s, top_k=%d, 命中=%d",
            normalized_dept_id,
            is_active,
            effective_top_k,
            len(results),
        )
        return results

    # ------------------------------------------------------------------
    # BM25 关键词检索
    # ------------------------------------------------------------------
    def bm25_search(
        self,
        query: str,
        dept_id: str,
        top_k: int = 10,
    ) -> list[dict]:
        """按 BM25 分数检索当前部门的有效分块。

        与 :meth:`search` 共享同一套租户过滤与版本语义：
        只使用 ``is_active=True`` 的分块，绝不跨部门召回。

        Args:
            query: 用户查询文本。
            dept_id: 部门 ID，作为强制过滤条件。
            top_k: 返回条数，默认 10，最大 100。

        Returns:
            匹配的分块 payload 列表，额外附带 ``score``（BM25 分数），
            按分数降序排列；无命中时返回空列表。

        Raises:
            ValueError: query / dept_id 为空，或 top_k 非法。
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k 必须是正整数")

        normalized_dept_id = self._validate_dept_id(dept_id)
        effective_top_k = min(top_k, MAX_TOP_K)

        index = self._get_bm25_index(normalized_dept_id)
        results = index.search(query.strip(), top_k=effective_top_k)

        logger.info(
            "BM25 检索完成：dept_id=%s, top_k=%d, 索引分块=%d, 命中=%d",
            normalized_dept_id,
            effective_top_k,
            index.size,
            len(results),
        )
        return results

    def view_revision(self, dept_id: str) -> int:
        """本实例的部门变更序号。用于判断并行召回期间是否发生了版本切换。"""
        dept = self._validate_dept_id(dept_id)
        with _lock_keys(_VIEW_LOCKS, dept):
            return self._view_revisions.get(dept, 0)

    def _invalidate_view(self, dept_id: str) -> None:
        # 调用方持有该部门视图锁。写入结果不确定时也应使已有读结果失效。
        self._bm25_cache.pop(dept_id, None)
        self._view_revisions[dept_id] = self._view_revisions.get(dept_id, 0) + 1

    def _get_bm25_index(self, dept_id: str) -> BM25Index:
        """获取该部门的 BM25 索引，必要时从 Qdrant 重建。"""
        with _lock_keys(_VIEW_LOCKS, dept_id):
            if dept_id not in self._bm25_cache:
                self._bm25_cache[dept_id] = BM25Index(self._load_active_chunks(dept_id))
            return self._bm25_cache[dept_id]

    def _load_active_chunks(self, dept_id: str) -> list[dict]:
        """读取该部门当前有效版本的全部分块 payload，用于构建 BM25 索引。"""
        tenant_filter = Filter(
            must=[
                FieldCondition(
                    key=DEPT_ID_FIELD,
                    match=MatchValue(value=dept_id),
                ),
                FieldCondition(
                    key=IS_ACTIVE_FIELD,
                    match=MatchValue(value=True),
                ),
            ]
        )

        chunks: list[dict] = []
        offset = None

        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=tenant_filter,
                limit=DOCUMENT_SCAN_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:
                payload = dict(point.payload or {})
                # 防御性二次校验：过滤条件之外再确认部门与版本
                if payload.get(DEPT_ID_FIELD) != dept_id:
                    continue
                if payload.get(IS_ACTIVE_FIELD) is not True:
                    continue
                text = payload.get("text")
                if isinstance(text, str) and text.strip():
                    chunks.append(payload)

            if offset is None or len(chunks) >= MAX_BM25_DOCUMENTS:
                break

        if len(chunks) > MAX_BM25_DOCUMENTS:
            logger.warning(
                "BM25 索引达到单部门上限，仅取前 %d/%d 个分块：dept_id=%s",
                MAX_BM25_DOCUMENTS,
                len(chunks),
                dept_id,
            )
            chunks = chunks[:MAX_BM25_DOCUMENTS]

        logger.info(
            "BM25 语料加载完成：dept_id=%s, 分块=%d", dept_id, len(chunks)
        )
        return chunks

    # ------------------------------------------------------------------
    # 部门聚合
    # ------------------------------------------------------------------
    def list_departments(self, *, limit: int = MAX_DEPARTMENT_FACETS) -> list[dict]:
        """聚合当前有效版本中出现的部门及其分块数量。

        Args:
            limit: 最多返回的部门数量，默认 1000。

        Returns:
            ``[{"dept_id": "hr_dept", "count": 7}, ...]``，按 dept_id 升序排列。
            ``count`` 是该部门下 ``is_active=True`` 的向量点（子块）数量，
            不是文档数量。

        Raises:
            ValueError: limit 不是正整数。
            Exception: Qdrant 请求失败时原样抛出，由 API 层转换为 HTTP 错误。
        """
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit 必须是正整数")

        response = self._client.facet(
            collection_name=self._collection_name,
            key=DEPT_ID_FIELD,
            facet_filter=Filter(
                must=[
                    FieldCondition(
                        key=IS_ACTIVE_FIELD,
                        match=MatchValue(value=True),
                    )
                ]
            ),
            limit=min(limit, MAX_DEPARTMENT_FACETS),
            exact=True,
        )

        departments = [
            {"dept_id": str(hit.value), "count": int(hit.count)}
            for hit in response.hits
            if hit.value is not None
        ]
        departments.sort(key=lambda item: item["dept_id"].lower())

        logger.info(
            "部门聚合完成：collection=%s, 部门数=%d",
            self._collection_name,
            len(departments),
        )
        return departments

    # ------------------------------------------------------------------
    # 文档管理
    # ------------------------------------------------------------------
    def list_documents(
        self,
        *,
        dept_id: str | None = None,
        limit: int = MAX_DOCUMENT_LIST_ITEMS,
    ) -> list[dict]:
        """列出当前有效版本（``is_active=True``）的文档。

        由于同一 ``doc_id`` 可能存在于多个部门，文档的唯一键是
        ``(dept_id, doc_id)``。实现方式是按页扫描 payload 后在内存聚合，
        返回的 ``chunk_count`` 是该文档当前有效分块数量。

        Args:
            dept_id: 只看指定部门；为空时返回所有部门。
            limit: 最多返回的文档数量，默认 1000。

        Returns:
            ``[{"dept_id": ..., "doc_id": ..., "filename": ...,
            "doc_hash": ..., "chunk_count": ..., "indexed_at": ...}, ...]``，
            按部门、文档 ID 升序排列。

        Raises:
            ValueError: 参数非法，或扫描的点数超过安全上限。
            Exception: Qdrant 请求失败时原样抛出，由 API 层转换。

        说明：
            该接口需要遍历所有有效分块，文档量很大时性能会下降；
            数据规模较大时应改为维护独立的文档元数据表或使用分页查询。
        """
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit 必须是正整数")

        must: list[FieldCondition] = [
            FieldCondition(
                key=IS_ACTIVE_FIELD,
                match=MatchValue(value=True),
            )
        ]
        if dept_id is not None:
            must.append(
                FieldCondition(
                    key=DEPT_ID_FIELD,
                    match=MatchValue(value=self._validate_dept_id(dept_id)),
                )
            )

        groups: dict[tuple[str, str], dict] = {}
        scanned = 0
        offset = None

        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=Filter(must=must),
                limit=DOCUMENT_SCAN_PAGE_SIZE,
                offset=offset,
                with_payload=[
                    DEPT_ID_FIELD,
                    DOC_ID_FIELD,
                    DOC_HASH_FIELD,
                    FILENAME_FIELD,
                    INDEXED_AT_FIELD,
                ],
                with_vectors=False,
            )

            scanned += len(points)
            if scanned > MAX_DOCUMENT_SCAN_POINTS:
                raise ValueError(
                    f"有效分块超过 {MAX_DOCUMENT_SCAN_POINTS} 条，"
                    "无法一次性列出；请按部门筛选或改用文档元数据表"
                )

            for point in points:
                payload = point.payload or {}
                point_dept = payload.get(DEPT_ID_FIELD)
                point_doc = payload.get(DOC_ID_FIELD)
                if not isinstance(point_dept, str) or not point_dept:
                    continue
                if not isinstance(point_doc, str) or not point_doc:
                    continue

                key = (point_dept, point_doc)
                group = groups.get(key)
                if group is None:
                    group = {
                        "dept_id": point_dept,
                        "doc_id": point_doc,
                        "filename": payload.get(FILENAME_FIELD) or point_doc,
                        "doc_hash": payload.get(DOC_HASH_FIELD) or "",
                        "chunk_count": 0,
                        "indexed_at": None,
                    }
                    groups[key] = group

                group["chunk_count"] += 1
                indexed_at = payload.get(INDEXED_AT_FIELD)
                if isinstance(indexed_at, str) and (
                    group["indexed_at"] is None or indexed_at > group["indexed_at"]
                ):
                    group["indexed_at"] = indexed_at

            if offset is None:
                break

        documents = sorted(
            groups.values(),
            key=lambda item: (
                item["dept_id"].lower(),
                item["doc_id"].lower(),
            ),
        )

        logger.info(
            "文档列表聚合完成：collection=%s, 扫描点数=%d, 文档数=%d",
            self._collection_name,
            scanned,
            len(documents),
        )
        return documents[:limit]

    def move_document_department(
        self,
        *,
        doc_id: str,
        dept_id: str,
        new_dept_id: str,
    ) -> int:
        """把文档当前有效版本迁移到另一个部门。

        迁移复用原有向量，使用新点 ID 暂存并发布目标版本。

        安全约束：
        - 必须同时提供当前部门 ``dept_id``，避免只凭 ``doc_id`` 误改其他租户的数据
          （``doc_id`` 默认取文件名，不同部门很可能重名）；
        - 目标部门已存在同一 ``doc_id`` 的有效文档时拒绝迁移，避免产生两份有效版本；
        - 只迁移 ``is_active=True`` 的当前版本，历史版本留在原部门用于审计。

        Args:
            doc_id: 文档稳定标识。
            dept_id: 文档当前所属部门。
            new_dept_id: 目标部门。

        Returns:
            实际迁移的分块（向量点）数量。

        Raises:
            DocumentNotFoundError: 当前部门下没有该文档的有效版本。
            DocumentConflictError: 目标部门已存在同一 ``doc_id`` 的有效文档。
            ValueError: 参数非法或源/目标部门相同。
            Exception: Qdrant 请求失败时原样抛出，由 API 层转换。
        """
        normalized_doc_id = self._validate_doc_id(doc_id)
        source_dept = self._validate_dept_id(dept_id)
        target_dept = self._validate_dept_id(new_dept_id)

        if source_dept == target_dept:
            raise ValueError("目标部门与当前部门相同")

        with _lock_keys(
            _WRITE_LOCKS, (source_dept, normalized_doc_id), (target_dept, normalized_doc_id)
        ):
            return self._move_locked(normalized_doc_id, source_dept, target_dept)

    def _move_locked(self, normalized_doc_id: str, source_dept: str, target_dept: str) -> int:
        source_filter = self._active_document_filter(
            source_dept,
            normalized_doc_id,
        )
        source_count = int(
            self._client.count(
                collection_name=self._collection_name,
                count_filter=source_filter,
                exact=True,
            ).count
        )
        if source_count == 0:
            raise DocumentNotFoundError(
                f"部门 {source_dept} 下不存在有效文档 {normalized_doc_id}"
            )

        target_filter = self._active_document_filter(
            target_dept,
            normalized_doc_id,
        )
        target_count = int(
            self._client.count(
                collection_name=self._collection_name,
                count_filter=target_filter,
                exact=True,
            ).count
        )
        if target_count > 0:
            raise DocumentConflictError(
                f"目标部门 {target_dept} 已存在文档 {normalized_doc_id}，"
                "请先处理该文档或使用不同的 doc_id"
            )

        # 1. 读取源部门当前有效版本的全部分块（含向量）。
        #    必须先收集完再写入，避免新点混入后续分页导致重复处理。
        source_points: list = []
        offset = None
        while True:
            page, offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=source_filter,
                limit=DOCUMENT_SCAN_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            source_points.extend(page)
            if len(source_points) > MAX_MOVE_POINTS:
                raise ValueError(
                    f"文档分块超过 {MAX_MOVE_POINTS} 条，暂不支持一次性迁移；"
                    "请拆分为更小的文档或改用异步任务"
                )
            if offset is None:
                break

        if not source_points:
            # 计数与扫描之间可能发生并发删除，保持与 count 一致的行为
            raise DocumentNotFoundError(
                f"部门 {source_dept} 下不存在有效文档 {normalized_doc_id}"
            )

        if len(source_points) != source_count:
            raise RuntimeError("迁移读取的分块数与源文档不一致")
        new_points: list[PointStruct] = []
        old_ids: list = []
        for point in source_points:
            payload = dict(point.payload or {})
            if (payload.get(DEPT_ID_FIELD) != source_dept
                    or payload.get(DOC_ID_FIELD) != normalized_doc_id
                    or payload.get(IS_ACTIVE_FIELD) is not True):
                raise RuntimeError("迁移读取到与源文档不一致的分块")
            payload[DEPT_ID_FIELD] = target_dept
            payload.pop(IS_ACTIVE_FIELD)
            new_points.append(
                PointStruct(id=str(uuid.uuid4()), vector=point.vector, payload=payload)
            )
            old_ids.append(point.id)

        self._publish(new_points, old_ids, normalized_doc_id, source_dept, target_dept)

        # 删除旧点只是清理工作。即使失败，旧点已经停用，
        #    不会出现在检索或文档列表中，可稍后手动清理。
        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=old_ids,
                wait=True,
            )
        except Exception:
            logger.warning(
                "迁移后清理旧点失败（旧点已停用，不影响检索）：doc_id=%s",
                normalized_doc_id,
            )

        logger.info(
            "文档部门迁移完成：collection=%s, doc_id=%s, %s -> %s, 点数=%d",
            self._collection_name,
            normalized_doc_id,
            source_dept,
            target_dept,
            len(new_points),
        )
        return len(new_points)

    def delete_document(
        self,
        *,
        doc_id: str,
        dept_id: str,
    ) -> int:
        """删除文档在该部门下的**所有版本**（含历史版本）。

        文档管理页的“删除”会从集合中移除该文档的有效点和历史点。

        安全约束：
        - 必须提供 ``dept_id``，避免只凭 ``doc_id`` 误删其他租户的同名文档；
        - 只删除 ``(dept_id, doc_id)`` 完全匹配的点，不会影响其他部门。

        Args:
            doc_id: 文档稳定标识。
            dept_id: 文档所属部门。

        Returns:
            实际删除的向量点数量。

        Raises:
            DocumentNotFoundError: 该部门下不存在此文档的任何版本。
            ValueError: 参数非法。
            Exception: Qdrant 请求失败时原样抛出，由 API 层转换。
        """
        normalized_doc_id = self._validate_doc_id(doc_id)
        normalized_dept = self._validate_dept_id(dept_id)

        with _lock_keys(_WRITE_LOCKS, (normalized_dept, normalized_doc_id)):
            doc_filter = self._document_filter(normalized_dept, normalized_doc_id)
            point_count = int(self._client.count(
                collection_name=self._collection_name, count_filter=doc_filter, exact=True
            ).count)
            if point_count == 0:
                raise DocumentNotFoundError(
                    f"部门 {normalized_dept} 下不存在文档 {normalized_doc_id}"
                )
            with _lock_keys(_VIEW_LOCKS, normalized_dept):
                try:
                    self._check_write(self._client.delete(
                        collection_name=self._collection_name,
                        points_selector=doc_filter, wait=True,
                    ))
                finally:
                    self._invalidate_view(normalized_dept)
            return point_count

    @staticmethod
    def _check_write(result: Any) -> None:
        """wait=True 仍可能只收到已受理或超时状态，不能当作发布成功。"""
        if result.status != UpdateStatus.COMPLETED:
            raise RuntimeError(f"Qdrant 写入未确认完成，状态为 {result.status}")

    def _set_active(self, ids: list, value: bool) -> None:
        self._check_write(self._client.set_payload(
            collection_name=self._collection_name,
            payload={IS_ACTIVE_FIELD: value}, points=ids, wait=True,
        ))

    def _publish(
        self, points: list[PointStruct], old_ids: list, doc_id: str, *departments: str,
    ) -> None:
        """暂存、发布、补偿。独立 ID 保证清理时不会删除旧版本或其他部门的点。

        本进程的检索读锁仅覆盖最终切换。Qdrant 多次写入并非跨进程事务，
        进程崩溃或数据库持续不可用时仍需人工核对。
        """
        new_ids = [point.id for point in points]
        try:
            for start in range(0, len(points), UPSERT_BATCH_SIZE):
                self._check_write(self._client.upsert(
                    collection_name=self._collection_name,
                    points=points[start : start + UPSERT_BATCH_SIZE], wait=True,
                ))
        except Exception:
            # 请求超时也可能已经落盘，清理本次分配的全部 ID。
            self._rollback_new_points(new_ids, doc_id)
            raise

        with _lock_keys(_VIEW_LOCKS, *departments):
            try:
                self._set_active(new_ids, True)
                if old_ids:
                    self._set_active(old_ids, False)
            except Exception:
                if old_ids:
                    try:
                        self._set_active(old_ids, True)
                    except Exception:
                        logger.exception("恢复旧版本失败，需人工核对：doc_id=%s", doc_id)
                self._rollback_new_points(new_ids, doc_id)
                raise
            finally:
                for dept_id in departments:
                    self._invalidate_view(dept_id)

    def _rollback_new_points(self, point_ids: list, doc_id: str) -> None:
        """尽力撤回写入，数据库不可用时保留明确的人工核对日志。"""
        try:
            self._check_write(self._client.delete(
                collection_name=self._collection_name, points_selector=point_ids, wait=True,
            ))
        except Exception:
            logger.exception("撤回新版本失败，需人工核对：doc_id=%s, 点数=%d", doc_id, len(point_ids))
            try:
                self._set_active(point_ids, False)
            except Exception:
                logger.exception("停用残余新分块失败：doc_id=%s", doc_id)

    # ------------------------------------------------------------------
    # 版本控制
    # ------------------------------------------------------------------
    @classmethod
    def _resolve_doc_id(cls, docs: list[dict], doc_id: str | None) -> str:
        """确定本次入库的文档 ID，并校验 docs 中的 doc_id 是否一致。"""
        if doc_id is not None:
            return cls._validate_doc_id(doc_id)

        candidates = {
            doc[DOC_ID_FIELD].strip()
            for doc in docs
            if isinstance(doc, dict)
            and isinstance(doc.get(DOC_ID_FIELD), str)
            and doc[DOC_ID_FIELD].strip()
        }
        if not candidates:
            raise ValueError(
                "doc_id 不能为空：请传入稳定的文档标识（如文件名、业务主键或文档 UUID）。"
                "同一文档的多个版本必须使用同一个 doc_id，否则无法软删除旧版本"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"docs 中存在多个不同的 doc_id：{sorted(candidates)}；"
                "一次只能入库一个文档"
            )
        return cls._validate_doc_id(candidates.pop())

    @classmethod
    def _resolve_doc_hash(cls, docs: list[dict], doc_hash: str | None) -> str:
        """使用调用方提供的哈希，或基于子块文本自动计算。"""
        if doc_hash is None:
            return cls.compute_document_hash(docs)
        if not isinstance(doc_hash, str) or not doc_hash.strip():
            raise ValueError("doc_hash 必须是非空字符串")
        return doc_hash.strip()

    @staticmethod
    def compute_document_hash(docs: list[dict]) -> str:
        """基于子块文本计算文档内容哈希。

        使用 ``\\x1e`` 分隔子块，避免不同切分结果产生歧义拼接。
        注意：调整切块参数会改变哈希；如需跨切块版本保持稳定，
        请在调用方对原始文件字节计算哈希，并通过 ``doc_hash`` 传入。
        """
        if not isinstance(docs, list) or not docs:
            raise ValueError("docs 不能为空，无法计算文档哈希")

        texts: list[str] = []
        for index, doc in enumerate(docs):
            if not isinstance(doc, dict):
                raise TypeError(
                    f"第 {index} 条文档必须是字典，实际类型：{type(doc).__name__}"
                )
            text = doc.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"第 {index} 条文档的 text 不能为空")
            texts.append(text)

        canonical = "\x1e".join(texts)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _active_snapshot(self, dept_id: str, doc_id: str) -> tuple[list, set]:
        """读取有效点 ID 供版本切换和失败恢复，同时核对每个点的版本哈希。"""
        ids, hashes = [], set()
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=self._active_document_filter(dept_id, doc_id),
                limit=DOCUMENT_SCAN_PAGE_SIZE, offset=offset,
                with_payload=[DOC_HASH_FIELD], with_vectors=False,
            )
            for point in points:
                ids.append(point.id)
                hashes.add((point.payload or {}).get(DOC_HASH_FIELD))
            if offset is None:
                return ids, hashes

    @staticmethod
    def _document_filter(dept_id: str, doc_id: str) -> Filter:
        """构造“部门 + 文档”的过滤条件，不区分版本。

        ``doc_id`` 默认取文件名，不同部门可能存在同名文档，
        因此过滤条件必须同时包含 ``dept_id``。
        """
        return Filter(
            must=[
                FieldCondition(
                    key=DEPT_ID_FIELD,
                    match=MatchValue(value=dept_id),
                ),
                FieldCondition(
                    key=DOC_ID_FIELD,
                    match=MatchValue(value=doc_id),
                ),
            ]
        )

    @classmethod
    def _active_document_filter(cls, dept_id: str, doc_id: str) -> Filter:
        """构造部门、文档和当前有效版本的交集。"""
        base = cls._document_filter(dept_id, doc_id)
        return Filter(
            must=[
                *(base.must or []),
                FieldCondition(
                    key=IS_ACTIVE_FIELD,
                    match=MatchValue(value=True),
                ),
            ],
        )

    @staticmethod
    def _validate_doc_id(doc_id: Any) -> str:
        """校验文档 ID。文档 ID 只作为 payload 值参与过滤，不做字符集限制。"""
        if not isinstance(doc_id, str):
            raise ValueError(
                f"doc_id 必须是字符串，实际类型：{type(doc_id).__name__}"
            )

        normalized = doc_id.strip()
        if not normalized:
            raise ValueError("doc_id 不能为空")
        if len(normalized) > 256:
            raise ValueError("doc_id 长度不能超过 256 个字符")
        return normalized

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_dept_id(dept_id: Any, index: int | None = None) -> str:
        """校验并归一化部门 ID。

        部门 ID 只作为 payload 值参与过滤，不做字符集限制；
        但统一转为小写，避免 ``HR_dept`` 与 ``hr_dept`` 被当成两个租户
        （Qdrant 的 keyword 匹配区分大小写）。历史数据可用
        ``scripts/normalize_dept_ids.py`` 一次性迁移。
        """
        location = f"第 {index} 条文档的 " if index is not None else ""
        return normalize_dept_id(dept_id, field=f"{location}dept_id")


_retriever_init_lock = threading.Lock()


@lru_cache(maxsize=1)
def _cached_retriever() -> QdrantRetriever:
    return QdrantRetriever()


def get_retriever() -> QdrantRetriever:
    """冷启动也只构造一个检索器，避免并发初次调用各自持有旧缓存。"""
    with _retriever_init_lock:
        return _cached_retriever()
