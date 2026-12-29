"""文档上传与入库接口。

协议：
- ``POST /api/docs/upload``，``multipart/form-data``
  - ``file``: PDF 文件（必填）
  - ``dept_id``: 部门 ID（必填，作为多租户隔离字段）
  - ``doc_id``: 文档稳定标识（可选，默认使用原始文件名）
- 返回 JSON，包含切块数量、版本状态、写入/停用点数等。
- ``GET /api/docs``：列出当前有效版本的文档及其所属部门。
- ``GET /api/docs/departments``：按 dept_id 聚合当前有效版本的分块数量。
- ``PATCH /api/docs/{doc_id}/department``：把文档当前有效版本迁移到目标部门。
- ``DELETE /api/docs/{doc_id}``：删除文档在指定部门下的所有版本（含历史版本）。

处理流程：
    保存临时文件 -> 页级诊断（可选 OCR 扫描页）-> PDF 解析为 Markdown
    -> Parent-Child 切块 -> Embedding + 写入 Qdrant（带 doc_hash 版本控制）
    -> 删除临时文件

OCR：
- 始终执行页级诊断，响应中的 ``ocr`` 与 ``warnings`` 会说明扫描页/空白页；
- ``OCR_MODE=auto`` 对无文本层的扫描页调用本地 OCR，``force`` 重新识别含图页；
- OCR 引擎未安装时自动降级为“仅诊断”，不会阻断文字版 PDF 入库。

权限：
- 本模块所有接口仅限管理员（``role=admin``）；
- 未登录返回 401，非管理员返回 403，判断发生在任何业务逻辑之前。

状态码：
- 200: 入库成功（含 ``unchanged``，表示内容未修改）
- 400: 文件为空、类型不支持、解析失败、切块为空
- 401: 未登录或 Token 无效
- 403: 非管理员
- 413: 文件超过大小上限
- 502: Embedding 服务调用失败
- 503: Embedding 未配置
- 500: 其他未预期错误

说明：
- ``doc_hash`` 使用原始文件字节的 SHA-256，调整切块参数不会误判为“内容已修改”；
- 同一部门和文档的入库哈希与分块数一致时返回 ``unchanged``；
- 检索器按文档串行写入并暂存新分块，切换失败时尝试恢复旧版本。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException

from app.api.auth import CurrentUser, require_admin
from app.config import settings
from app.core.chunking import PageSpan, process_document
from app.core.embedding import EmbeddingConfigurationError, EmbeddingServiceError
from app.core.ocr import OcrConfig, OcrReport, extract_markdown
from app.core.pdf_parser import PDFParseError
from app.core.retriever import (
    MAX_DOCUMENT_LIST_ITEMS,
    DocumentConflictError,
    DocumentNotFoundError,
    get_retriever,
)
from app.core.tenant import normalize_dept_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/docs", tags=["文档管理"])

# 临时文件目录（相对于服务启动目录，即项目根目录）
TMP_DIR = Path("tmp")

# 单个文件大小上限
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_UPLOAD_MB = MAX_UPLOAD_BYTES // (1024 * 1024)

# 分块读取大小，避免一次把大文件读进内存
READ_CHUNK_SIZE = 1024 * 1024

# 部门 ID 长度上限由 app.core.tenant 统一维护；这里只保留文档 ID 上限
MAX_DOC_ID_LENGTH = 256


class UploadResponse(BaseModel):
    """文档入库结果。"""

    doc_id: str = Field(description="文档稳定标识")
    dept_id: str = Field(description="所属部门")
    filename: str = Field(description="上传时的原始文件名")
    status: Literal["created", "updated", "unchanged"] = Field(
        description="created=首次入库，updated=新版本已生效，unchanged=内容未修改"
    )
    message: str = Field(description="可直接展示给用户的结果说明")
    chunk_count: int = Field(description="本次切分得到的子块数量")
    parent_count: int = Field(description="本次切分得到的父块数量")
    written_points: int = Field(description="本次写入的向量点数")
    deactivated_points: int = Field(description="本次停用的旧版本点数")
    doc_hash: str = Field(description="原始文件字节的 SHA-256")
    ingest_hash: str = Field(
        description=(
            "入库版本哈希，涵盖文件、解析结果、页码、切块参数和向量模型"
        )
    )
    size_bytes: int = Field(description="文件大小（字节）")
    elapsed_seconds: float = Field(description="服务端处理耗时（秒）")
    ocr: dict = Field(
        description="页级诊断与 OCR 结果（P0/P1）：页面分类、识别页号、引擎状态等"
    )
    warnings: list[str] = Field(
        description="可展示给用户的提示，如扫描页识别结果、空白页跳过、OCR 不可用等"
    )


class DepartmentSummary(BaseModel):
    """部门聚合结果。"""

    dept_id: str = Field(description="部门 ID")
    count: int = Field(
        description="该部门下当前有效版本的分块数量（is_active=True 的向量点）"
    )


class DocumentSummary(BaseModel):
    """文档管理列表项。"""

    doc_id: str = Field(description="文档稳定标识")
    dept_id: str = Field(description="所属部门")
    filename: str = Field(description="上传时的原始文件名；历史数据回退为 doc_id")
    doc_hash: str = Field(description="当前有效版本的 SHA-256")
    chunk_count: int = Field(description="当前有效版本的分块数量")
    indexed_at: str | None = Field(description="最近一次入库时间（UTC ISO 8601）")


class UpdateDepartmentRequest(BaseModel):
    """修改文档所属部门的请求体。"""

    dept_id: str = Field(
        description=(
            "文档当前所属部门。必须显式提供，用于定位文档并防止跨租户误改："
            "doc_id 默认取文件名，不同部门可能存在同名文档"
        )
    )
    new_dept_id: str = Field(description="目标部门 ID")


class UpdateDepartmentResponse(BaseModel):
    """修改文档所属部门的结果。"""

    doc_id: str = Field(description="文档稳定标识")
    dept_id: str = Field(description="迁移前部门")
    new_dept_id: str = Field(description="迁移后部门")
    updated_points: int = Field(description="实际更新的有效分块数量")
    message: str = Field(description="可直接展示给用户的结果说明")


class DeleteDocumentResponse(BaseModel):
    """删除文档的结果。"""

    doc_id: str = Field(description="文档稳定标识")
    dept_id: str = Field(description="文档所属部门")
    deleted_points: int = Field(description="实际删除的向量点数量（含历史版本）")
    message: str = Field(description="可直接展示给用户的结果说明")


@router.get(
    "/departments",
    response_model=list[DepartmentSummary],
    summary="查询已入库部门",
)
async def get_departments(
    current_user: CurrentUser = Depends(require_admin),
) -> list[DepartmentSummary]:
    """按 ``dept_id`` 聚合当前有效版本的分块数量。

    ``count`` 统计的是向量点（子块）数量，不是文档数量。
    """
    try:
        rows = await asyncio.to_thread(_list_departments_sync)
    except ResponseHandlingException as exc:
        logger.exception("查询部门列表失败：Qdrant 不可用")
        raise HTTPException(
            status_code=503,
            detail="向量数据库不可用，请稍后重试",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("查询部门列表失败")
        raise HTTPException(
            status_code=500,
            detail="查询部门列表失败",
        ) from exc

    return [DepartmentSummary(**row) for row in rows]


@router.get(
    "",
    response_model=list[DocumentSummary],
    summary="列出已入库文档",
)
async def get_documents(
    current_user: CurrentUser = Depends(require_admin),
    dept_id: str | None = Query(
        None,
        description="只看指定部门；不传则返回所有部门",
    ),
    limit: int = Query(
        MAX_DOCUMENT_LIST_ITEMS,
        ge=1,
        le=MAX_DOCUMENT_LIST_ITEMS,
        description="最多返回的文档数量",
    ),
) -> list[DocumentSummary]:
    """列出当前有效版本（``is_active=True``）的文档。

    文档唯一键是 ``(dept_id, doc_id)``：``doc_id`` 默认取文件名，
    不同部门可能存在同名文档，因此不能只用 ``doc_id`` 定位。
    """
    normalized_dept = _normalize_dept_id(dept_id) if dept_id is not None else None

    try:
        rows = await asyncio.to_thread(
            _list_documents_sync,
            normalized_dept,
            limit,
        )
    except ValueError as exc:
        logger.warning("文档列表参数不合法：%s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResponseHandlingException as exc:
        logger.exception("查询文档列表失败：Qdrant 不可用")
        raise HTTPException(
            status_code=503,
            detail="向量数据库不可用，请稍后重试",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("查询文档列表失败")
        raise HTTPException(
            status_code=500,
            detail="查询文档列表失败",
        ) from exc

    return [DocumentSummary(**row) for row in rows]


@router.patch(
    "/{doc_id:path}/department",
    response_model=UpdateDepartmentResponse,
    summary="修改文档所属部门",
)
async def update_document_department(
    doc_id: str,
    request: UpdateDepartmentRequest,
    current_user: CurrentUser = Depends(require_admin),
) -> UpdateDepartmentResponse:
    """把文档当前有效版本迁移到目标部门。

    - 只更新 ``is_active=True`` 的分块，历史版本仍留在原部门；
    - 必须提供当前部门 ``dept_id``，避免只凭 ``doc_id`` 误改其他租户的数据；
    - 目标部门已存在同一 ``doc_id`` 的有效文档时返回 409，避免出现两份有效版本。
    """
    normalized_doc_id = _normalize_path_doc_id(doc_id)
    source_dept = _normalize_dept_id(request.dept_id)
    target_dept = _normalize_dept_id(request.new_dept_id)

    if source_dept == target_dept:
        raise HTTPException(
            status_code=400,
            detail="目标部门与当前部门相同，无需修改",
        )

    try:
        updated_points = await asyncio.to_thread(
            _move_document_department_sync,
            normalized_doc_id,
            source_dept,
            target_dept,
        )
    except DocumentNotFoundError as exc:
        logger.warning(
            "文档不存在，无法迁移部门：dept_id=%s, doc_id=%s",
            source_dept,
            normalized_doc_id,
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentConflictError as exc:
        logger.warning(
            "目标部门已存在同名文档：dept_id=%s, new_dept_id=%s, doc_id=%s",
            source_dept,
            target_dept,
            normalized_doc_id,
        )
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("修改文档部门参数不合法：%s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResponseHandlingException as exc:
        logger.exception("修改文档部门失败：Qdrant 不可用")
        raise HTTPException(
            status_code=503,
            detail="向量数据库不可用，请稍后重试",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("修改文档部门失败：doc_id=%s", normalized_doc_id)
        raise HTTPException(
            status_code=500,
            detail="修改文档部门失败",
        ) from exc

    logger.info(
        "文档部门修改成功：doc_id=%s, %s -> %s, 更新点数=%d",
        normalized_doc_id,
        source_dept,
        target_dept,
        updated_points,
    )
    return UpdateDepartmentResponse(
        doc_id=normalized_doc_id,
        dept_id=source_dept,
        new_dept_id=target_dept,
        updated_points=updated_points,
        message=(
            f"已将文档 {normalized_doc_id} 从 {source_dept} 迁移到 "
            f"{target_dept}，更新 {updated_points} 个有效分块"
        ),
    )


@router.delete(
    "/{doc_id:path}",
    response_model=DeleteDocumentResponse,
    summary="删除文档",
)
async def delete_document(
    doc_id: str,
    current_user: CurrentUser = Depends(require_admin),
    dept_id: str = Query(
        ...,
        description=(
            "文档所属部门。必须显式提供，避免只凭 doc_id 误删其他租户的同名文档"
        ),
    ),
) -> DeleteDocumentResponse:
    """删除文档在指定部门下的所有版本（含历史版本）。

    - 不做软删除：历史版本同样会被移除，避免继续占用存储；
    - 只删除 ``(dept_id, doc_id)`` 完全匹配的点，其他部门不受影响；
    - 文档不存在时返回 404。
    """
    normalized_doc_id = _normalize_path_doc_id(doc_id)
    normalized_dept = _normalize_dept_id(dept_id)

    try:
        deleted_points = await asyncio.to_thread(
            _delete_document_sync,
            normalized_doc_id,
            normalized_dept,
        )
    except DocumentNotFoundError as exc:
        logger.warning(
            "文档不存在，无法删除：dept_id=%s, doc_id=%s",
            normalized_dept,
            normalized_doc_id,
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("删除文档参数不合法：%s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResponseHandlingException as exc:
        logger.exception("删除文档失败：Qdrant 不可用")
        raise HTTPException(
            status_code=503,
            detail="向量数据库不可用，请稍后重试",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("删除文档失败：doc_id=%s", normalized_doc_id)
        raise HTTPException(
            status_code=500,
            detail="删除文档失败",
        ) from exc

    logger.info(
        "文档删除成功：doc_id=%s, dept_id=%s, 删除点数=%d",
        normalized_doc_id,
        normalized_dept,
        deleted_points,
    )
    return DeleteDocumentResponse(
        doc_id=normalized_doc_id,
        dept_id=normalized_dept,
        deleted_points=deleted_points,
        message=(
            f"已从 {normalized_dept} 删除文档 {normalized_doc_id}，"
            f"共移除 {deleted_points} 个分块"
        ),
    )


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="上传 PDF 并入库",
)
async def upload_document(
    current_user: CurrentUser = Depends(require_admin),
    file: UploadFile = File(..., description="待入库的 PDF 文件"),
    dept_id: str = Form(..., description="部门 ID，用于多租户隔离"),
    doc_id: str | None = Form(
        None,
        description="文档稳定标识；同一文档的多个版本必须保持一致，默认使用文件名",
    ),
) -> UploadResponse:
    """接收 PDF，解析、切块、向量化并写入 Qdrant。"""
    started = time.perf_counter()

    normalized_dept = _normalize_dept_id(dept_id)
    filename = _normalize_filename(file.filename)
    _validate_pdf_suffix(filename)
    stable_doc_id = _normalize_doc_id(doc_id, filename)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    # 使用随机文件名，避免原始文件名中的路径分隔符或特殊字符造成路径穿越
    temp_path = TMP_DIR / f"{uuid.uuid4().hex}.pdf"

    try:
        size_bytes, doc_hash = await _save_upload(file, temp_path)
        markdown, ocr_report = await _parse_pdf(temp_path, filename)
        docs = await _chunk_markdown(markdown, normalized_dept, ocr_report.page_spans)
        ingest_hash = _compute_ingest_hash(doc_hash, markdown, ocr_report)
        result = await _ingest(docs, stable_doc_id, ingest_hash, filename)

        elapsed = round(time.perf_counter() - started, 3)
        logger.info(
            "文档入库完成：dept_id=%s, doc_id=%s, 状态=%s, 子块=%d, "
            "写入=%d, 停用=%d, 耗时=%.2fs",
            normalized_dept,
            stable_doc_id,
            result.status,
            len(docs),
            result.written_points,
            result.deactivated_points,
            elapsed,
        )

        return UploadResponse(
            doc_id=result.doc_id,
            dept_id=normalized_dept,
            filename=filename,
            status=result.status,
            message=result.message,
            chunk_count=len(docs),
            parent_count=len(
                {
                    doc["parent_id"]
                    for doc in docs
                    if isinstance(doc.get("parent_id"), str)
                }
            ),
            written_points=result.written_points,
            deactivated_points=result.deactivated_points,
            doc_hash=doc_hash,
            ingest_hash=result.doc_hash,
            size_bytes=size_bytes,
            elapsed_seconds=elapsed,
            ocr=ocr_report.as_dict(),
            warnings=ocr_report.warnings(),
        )
    finally:
        await _remove_temp_file(temp_path)


# =====================================================================
# 内部步骤
# =====================================================================
async def _save_upload(
    file: UploadFile,
    destination: Path,
) -> tuple[int, str]:
    """流式保存上传文件，同时计算 SHA-256。

    Returns:
        (文件字节数, 十六进制 SHA-256)
    """
    hasher = hashlib.sha256()
    size = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(READ_CHUNK_SIZE)
                if not chunk:
                    break

                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过大小上限（{MAX_UPLOAD_MB} MB）",
                    )

                hasher.update(chunk)
                output.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("保存上传文件失败：%s", destination)
        raise HTTPException(status_code=500, detail="保存上传文件失败") from exc

    if size == 0:
        raise HTTPException(status_code=400, detail="上传文件为空")

    return size, hasher.hexdigest()


async def _parse_pdf(path: Path, filename: str) -> tuple[str, OcrReport]:
    """在线程池中执行 PDF 解析 + 扫描页 OCR，避免阻塞事件循环。"""
    cfg = OcrConfig(
        mode=settings.ocr_mode,
        engine=settings.ocr_engine,
        languages=tuple(
            lang.strip()
            for lang in settings.ocr_languages.split(",")
            if lang.strip()
        ),
        dpi=settings.ocr_dpi,
        min_text_chars=settings.ocr_min_text_chars,
        image_area_ratio=settings.ocr_image_area_ratio,
        image_max_text_chars=settings.ocr_image_max_text_chars,
        image_region_min_area_ratio=settings.ocr_image_region_min_area_ratio,
        min_confidence=settings.ocr_min_confidence,
        max_pages=settings.ocr_max_pages,
        timeout_seconds=settings.ocr_timeout_seconds,
    )
    try:
        markdown, report = await asyncio.to_thread(extract_markdown, path, cfg)
        logger.info(
            "PDF 解析完成：file=%s, pages=%d, text_pages=%s, ocr_pages=%s, "
            "failed_pages=%s, engine=%s, used=%s",
            filename,
            report.pages_total,
            report.pages_text,
            report.pages_ocr,
            report.pages_failed,
            report.engine,
            report.used,
        )
        return markdown, report
    except PDFParseError as exc:
        logger.warning("PDF 解析失败：file=%s, error=%s", filename, exc)
        raise HTTPException(
            status_code=400,
            detail=f"PDF 解析失败：{exc}",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("PDF 解析出现未预期异常：file=%s", filename)
        raise HTTPException(status_code=400, detail="PDF 解析失败") from exc


async def _chunk_markdown(
    markdown: str, dept_id: str, page_spans: list[PageSpan],
) -> list[dict]:
    """在线程池中执行 Parent-Child 切块。"""
    try:
        docs = await asyncio.to_thread(
            process_document, markdown, dept_id, page_spans=page_spans
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("文档切块失败：dept_id=%s", dept_id)
        raise HTTPException(status_code=400, detail=f"文档切分失败：{exc}") from exc

    if not docs:
        raise HTTPException(
            status_code=400,
            detail="未能从文档中提取有效内容（文档可能为空或只有图片）",
        )
    return docs


def _list_departments_sync() -> list[dict]:
    """同步执行 Qdrant facet 聚合（在线程池中调用）。"""
    retriever = get_retriever()
    return retriever.list_departments()


def _list_documents_sync(
    dept_id: str | None,
    limit: int,
) -> list[dict]:
    """同步执行文档列表聚合（在线程池中调用）。"""
    retriever = get_retriever()
    return retriever.list_documents(dept_id=dept_id, limit=limit)


def _move_document_department_sync(
    doc_id: str,
    dept_id: str,
    new_dept_id: str,
) -> int:
    """同步执行文档部门迁移（在线程池中调用）。"""
    retriever = get_retriever()
    return retriever.move_document_department(
        doc_id=doc_id,
        dept_id=dept_id,
        new_dept_id=new_dept_id,
    )


def _delete_document_sync(doc_id: str, dept_id: str) -> int:
    """同步执行文档删除（在线程池中调用）。"""
    retriever = get_retriever()
    return retriever.delete_document(doc_id=doc_id, dept_id=dept_id)


def _compute_ingest_hash(
    doc_hash: str,
    markdown: str,
    ocr_report: OcrReport,
) -> str:
    """同一文件的解析、页码、切分或向量模型变更时，显式重传可更新索引。"""
    fingerprint = json.dumps(
        ["pdf-v2", doc_hash, ocr_report.page_spans, settings.chunk_size,
         settings.chunk_overlap, settings.embedding_model, settings.embedding_dim],
        separators=(",", ":"),
    )
    digest = hashlib.sha256(fingerprint.encode("utf-8"))
    digest.update(markdown.encode("utf-8"))
    return digest.hexdigest()


def _ingest_sync(
    docs: list[dict],
    doc_id: str,
    doc_hash: str,
    filename: str | None,
):
    """同步执行 Embedding + Qdrant 写入（在线程池中调用）。"""
    retriever = get_retriever()
    return retriever.add_documents(
        docs,
        doc_id=doc_id,
        doc_hash=doc_hash,
        filename=filename,
    )


async def _ingest(
    docs: list[dict],
    doc_id: str,
    doc_hash: str,
    filename: str | None = None,
):
    """在线程池中执行向量化与入库。"""
    try:
        return await asyncio.to_thread(
            _ingest_sync,
            docs,
            doc_id,
            doc_hash,
            filename,
        )
    except EmbeddingConfigurationError as exc:
        logger.exception("Embedding 未配置：%s", exc)
        raise HTTPException(
            status_code=503,
            detail="Embedding 服务未配置，请联系管理员",
        ) from exc
    except EmbeddingServiceError as exc:
        logger.exception("Embedding 调用失败：%s", exc)
        raise HTTPException(
            status_code=502,
            detail="向量化服务调用失败，请稍后重试",
        ) from exc
    except ResponseHandlingException as exc:
        logger.exception("向量数据库不可用：doc_id=%s", doc_id)
        raise HTTPException(
            status_code=503,
            detail="向量数据库不可用，请稍后重试",
        ) from exc
    except (TypeError, ValueError) as exc:
        logger.warning("入库参数不合法：doc_id=%s, error=%s", doc_id, exc)
        raise HTTPException(status_code=400, detail=f"入库参数不合法：{exc}") from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("文档入库失败：doc_id=%s", doc_id)
        raise HTTPException(status_code=500, detail="文档入库失败") from exc


# =====================================================================
# 参数校验与临时文件清理
# =====================================================================
def _normalize_dept_id(value: str) -> str:
    """校验并统一转为小写，避免同一部门因大小写不同被拆成两个租户。"""
    try:
        return normalize_dept_id(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _normalize_filename(value: str | None) -> str:
    filename = Path((value or "").strip()).name
    if not filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    return filename


def _validate_pdf_suffix(filename: str) -> None:
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="仅支持 PDF 文件（后缀 .pdf）",
        )


def _normalize_doc_id(value: str | None, filename: str) -> str:
    """文档稳定标识：优先使用显式传入值，否则回退到原始文件名。"""
    candidate = (value or "").strip() or filename
    if len(candidate) > MAX_DOC_ID_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"doc_id 长度不能超过 {MAX_DOC_ID_LENGTH} 个字符",
        )
    return candidate


def _normalize_path_doc_id(value: str) -> str:
    """校验路径参数中的 doc_id（不允许为空）。"""
    normalized = (value or "").strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="doc_id 不能为空")
    if len(normalized) > MAX_DOC_ID_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"doc_id 长度不能超过 {MAX_DOC_ID_LENGTH} 个字符",
        )
    return normalized


async def _remove_temp_file(path: Path) -> None:
    """删除临时文件。

    Windows 上杀毒软件 / 索引服务可能短暂占用刚写入的文件，
    因此失败后做少量重试；仍失败时记录完整原因，便于排查。
    使用 ``asyncio.sleep`` 而不是 ``time.sleep``，避免阻塞事件循环。
    """
    last_error: OSError | None = None

    for attempt in range(3):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError as exc:
            last_error = exc
            await asyncio.sleep(0.1 * (attempt + 1))

    logger.warning(
        "临时文件删除失败，请手动清理：%s（%s: %s）",
        path,
        type(last_error).__name__ if last_error else "OSError",
        last_error,
    )


__all__ = [
    "DeleteDocumentResponse",
    "DepartmentSummary",
    "DocumentSummary",
    "UpdateDepartmentRequest",
    "UpdateDepartmentResponse",
    "UploadResponse",
    "router",
]
