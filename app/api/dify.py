"""Dify 外部知识库适配接口。

Dify 在「知识库 → 连接外部知识库」中注册本服务后，会以如下契约调用：

- ``POST {注册地址}/retrieval``
- 鉴权：``Authorization: Bearer {API_KEY}``
- 请求：``knowledge_id`` + ``query`` + ``retrieval_setting``
  （``top_k``、``score_threshold``，阈值 0.0 表示不过滤）
- 响应：``{"records": [{"content": ..., "score": ..., "title": ...,
  "metadata": {...}}]}``；无命中时返回 ``{"records": []}``

映射关系：``knowledge_id`` 直接作为 ``dept_id`` 参与 Qdrant 强过滤，
因此每个部门应注册为一个独立的外部知识库。

说明：
- 本接口只做「检索」，答案生成与提示词由 Dify 负责；
  现有的 condense / evaluate / rewrite / generate 链路不会执行；
- ``metadata_condition`` 限定可过滤字段及操作，始终叠加部门和有效版本限制；
- ``score`` 为余弦相似度裁剪到 ``[0, 1]``，用于 Dify 的阈值过滤。
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from app.config import settings
from app.core.retriever import MAX_TOP_K, get_retriever
from app.core.tenant import normalize_dept_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/dify", tags=["Dify 适配"])


class RetrievalSetting(BaseModel):
    """Dify 的检索参数。"""

    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K, description="返回条数")
    score_threshold: float | None = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="相似度下限，0.0 表示不过滤",
    )


MetadataValue = Annotated[str, Field(min_length=1, max_length=512)]


class MetadataCondition(BaseModel):
    """仅允许已知字符串字段。操作和值不匹配时明确拒绝请求。"""

    model_config = ConfigDict(extra="forbid")
    name: Literal["doc_id", "filename", "parent_id"]
    comparison_operator: Literal["is", "in"]
    value: MetadataValue | Annotated[list[MetadataValue], Field(min_length=1, max_length=50)]

    @model_validator(mode="after")
    def _validate_value(self) -> "MetadataCondition":
        if (self.comparison_operator == "is") != isinstance(self.value, str):
            raise ValueError("is 需要字符串，in 需要字符串数组")
        return self

    def as_filter(self) -> FieldCondition:
        match = (
            MatchValue(value=self.value)
            if isinstance(self.value, str) else MatchAny(any=self.value)
        )
        return FieldCondition(key=self.name, match=match)


class MetadataFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    logical_operator: Literal["and", "or"] = "and"
    conditions: list[MetadataCondition] = Field(max_length=20)

    def as_filter(self) -> Filter | None:
        clauses = [c.as_filter() for c in self.conditions]
        if not clauses:
            return None
        return Filter(must=clauses) if self.logical_operator == "and" else Filter(should=clauses)


class DifyRetrievalRequest(BaseModel):
    """Dify 外部知识库检索请求。"""

    knowledge_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="外部知识库 ID；本服务将其作为 dept_id",
    )
    query: str = Field(..., min_length=1, max_length=4000, description="检索问题")
    retrieval_setting: RetrievalSetting = Field(
        default_factory=RetrievalSetting,
        description="检索参数",
    )
    metadata_condition: MetadataFilter | None = Field(
        default=None,
        description="按 doc_id、filename、parent_id 进行 is 或 in 过滤",
    )

    @field_validator("knowledge_id", "query")
    @classmethod
    def _strip_and_validate(cls, value: str) -> str:
        """去掉首尾空白，并拒绝纯空白字符串。"""
        normalized = value.strip()
        if not normalized:
            raise ValueError("不能为空或仅包含空白字符")
        return normalized

    @field_validator("knowledge_id")
    @classmethod
    def _normalize_knowledge_id(cls, value: str) -> str:
        """knowledge_id 直接作为 dept_id，统一小写以匹配知识库。"""
        return normalize_dept_id(value, field="knowledge_id")


class DifyRecord(BaseModel):
    """Dify 要求单条记录包含 content / score / title / metadata。"""

    content: str
    score: float
    title: str
    metadata: dict[str, Any]


class DifyRetrievalResponse(BaseModel):
    """Dify 外部知识库检索响应。"""

    records: list[DifyRecord]


def verify_dify_token(
    authorization: str | None = Header(
        default=None,
        description="Dify 发送的 Authorization: Bearer <API_KEY>",
    ),
) -> None:
    """校验 ``Authorization: Bearer <key>``。

    ``DIFY_API_KEY`` 未配置时拒绝访问。
    """
    expected = (
        settings.dify_api_key.get_secret_value().strip()
        if settings.dify_api_key
        else ""
    )
    if not expected:
        raise HTTPException(status_code=401, detail="未启用 Dify 检索")

    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="缺少 Bearer 凭证")

    if not secrets.compare_digest(token.strip().encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="API Key 无效")


@router.post(
    "/retrieval",
    summary="Dify 外部知识库检索",
    response_model=DifyRetrievalResponse,
)
async def dify_retrieval(
    payload: DifyRetrievalRequest,
    _: None = Depends(verify_dify_token),
) -> DifyRetrievalResponse:
    """按 ``knowledge_id``（部门）检索子块并转换为 Dify 记录格式。"""
    allowed = settings.dify_allowed_depts
    if (settings.app_env == "prod" or allowed) and payload.knowledge_id not in allowed:
        raise HTTPException(status_code=403, detail="当前服务未获该部门授权")

    try:
        # 首次初始化也会访问 Qdrant，不能在事件循环中同步执行。
        retriever = await asyncio.to_thread(get_retriever)
        metadata = payload.metadata_condition
        chunks = await asyncio.to_thread(
            retriever.search,
            query=payload.query,
            dept_id=payload.knowledge_id,
            top_k=payload.retrieval_setting.top_k,
            metadata_filter=metadata.as_filter() if metadata else None,
        )
    except ValueError:
        # 查询/部门参数问题通常来自调用方，直接回 400 便于 Dify 侧定位
        logger.exception(
            "Dify 检索参数非法：knowledge_id=%s", payload.knowledge_id
        )
        raise HTTPException(status_code=400, detail="检索参数非法") from None
    except Exception:
        logger.exception(
            "Dify 检索失败：knowledge_id=%s", payload.knowledge_id
        )
        raise HTTPException(
            status_code=503, detail="检索服务暂时不可用，请稍后重试"
        ) from None

    threshold = payload.retrieval_setting.score_threshold or 0.0
    records: list[DifyRecord] = []

    for chunk in chunks:
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            continue

        # Qdrant 的 COSINE 距离返回 [-1, 1]，Dify 只接受 [0, 1]
        score = min(1.0, max(0.0, float(chunk.get("score", 0.0))))
        if threshold > 0.0 and score < threshold:
            continue

        doc_id = str(chunk.get("doc_id") or "")
        filename = chunk.get("filename")
        title = filename if isinstance(filename, str) and filename else doc_id

        records.append(
            DifyRecord(
                content=text,
                score=round(score, 6),
                title=title,
                # metadata 不能为 null，否则 Dify 侧处理会报错
                metadata={
                    "dept_id": chunk.get("dept_id", payload.knowledge_id),
                    "doc_id": doc_id,
                    "parent_id": chunk.get("parent_id", ""),
                    "filename": title,
                    "indexed_at": chunk.get("indexed_at", ""),
                    **{k: chunk[k] for k in ("page_start", "page_end", "chunk_type") if k in chunk},
                },
            )
        )

    logger.info(
        "Dify 检索完成：knowledge_id=%s, top_k=%d, threshold=%.3f, 返回=%d",
        payload.knowledge_id,
        payload.retrieval_setting.top_k,
        threshold,
        len(records),
    )
    return DifyRetrievalResponse(records=records)
