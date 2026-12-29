"""扫描件 OCR 与页级诊断（P0 + P1）。

P0 —— 逐页诊断：
    即使 OCR 关闭，也逐页统计“文本层字符数 / 图片数”，把页面分为
    文本页、扫描页、空白页三类。混合文档里被静默丢弃的无文本扫描页，
    现在会以 :class:`OcrReport` 和 warnings 显式暴露给调用方。

P1 —— 扫描页 OCR：
    对判定为扫描页的页面渲染成图片，调用本地 OCR 引擎识别，再按页序
    拼回 Markdown，交给既有的 Parent-Child 切块链路。OCR 引擎未安装时
    自动降级为 P0（仅诊断 + 警告），不中断上传。

引擎抽象：
    :class:`OcrEngine` 只暴露 ``recognize(image_bytes, languages)``，
    与具体实现解耦。当前内置 ``rapidocr``（依赖 rapidocr-onnxruntime），
    未安装或初始化失败时返回 ``None`` 并走降级路径。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pymupdf
import pymupdf4llm

from app.core.chunking import PageSpan
from app.core.pdf_parser import PDFParseError, open_pdf

logger = logging.getLogger(__name__)

# 扫描页被 OCR 后，用该标题把整页内容包装成独立父块，
# 便于 chunker 按页切分，也避免整份扫描件被当做一个巨型父块。
OCR_PAGE_HEADING_TEMPLATE = "## 第 {page_no} 页（OCR）"

# OCR 模型加载昂贵且非线程安全：进程内缓存引擎，并串行执行识别，
# 避免多个并发上传同时加载模型造成 CPU/内存峰值。
_engine_cache: dict[str, "OcrEngine"] = {}
_engine_lock = threading.Lock()
_ocr_run_lock = threading.Lock()


@dataclass(frozen=True)
class OcrLine:
    """OCR 识别出的一行文本及其置信度与位置。"""

    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float


class OcrEngine(Protocol):
    """OCR 引擎接口。"""

    name: str

    def recognize(self, image_bytes: bytes, languages: list[str]) -> list[OcrLine]:
        """识别一张 PNG 图片中的文本行。

        Args:
            image_bytes: PNG 编码的图片字节。
            languages: 期望识别的语言列表（引擎可忽略，视实现而定）。

        Returns:
            识别出的文本行列表（无序，由调用方排序与过滤）。
        """
        ...


class RapidOcrEngine:
    """rapidocr-onnxruntime 引擎适配。

    默认模型为中文 + 英文，可离线本地运行，无需外部服务。
    """

    name = "rapidocr"

    def __init__(self) -> None:
        # 延迟导入：仅在真正需要 OCR 时才加载 onnxruntime 等重依赖
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def recognize(self, image_bytes: bytes, languages: list[str]) -> list[OcrLine]:
        # rapidocr-onnxruntime 直接接受 bytes / ndarray / 文件路径
        result = self._engine(image_bytes)
        return _parse_rapidocr_result(result)


@dataclass
class OcrConfig:
    """一次提取任务使用的 OCR 配置（由 API 层从 Settings 组装）。"""

    mode: str = "auto"  # off | auto | force
    engine: str = "rapidocr"
    languages: tuple[str, ...] = ("ch", "en")
    dpi: int = 200
    min_text_chars: int = 20
    image_area_ratio: float = 0.5
    image_max_text_chars: int = 200
    image_region_min_area_ratio: float = 0.1
    min_confidence: float = 0.5
    max_pages: int = 50
    timeout_seconds: float = 300.0


@dataclass
class OcrReport:
    """页级诊断与 OCR 执行结果。

    ``pages_ocr`` 记录“被选中需要 OCR”的页（不论引擎是否可用）；
    引擎不可用时 ``used=False`` 且 ``engine_error`` 有值，由 warnings 说明。
    """

    used: bool
    engine: str | None
    engine_error: str | None
    pages_total: int
    mode: str = "auto"
    pages_text: list[int] = field(default_factory=list)
    pages_ocr: list[int] = field(default_factory=list)
    pages_blank: list[int] = field(default_factory=list)
    pages_failed: list[int] = field(default_factory=list)
    pages_region_ocr: list[int] = field(default_factory=list)
    pages: list[dict] = field(default_factory=list)
    avg_confidence: float | None = None
    elapsed_seconds: float = 0.0
    # 仅供入库内部定位，避免将字符偏移暴露在上传接口。
    page_spans: list[PageSpan] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "used": self.used,
            "mode": self.mode,
            "engine": self.engine,
            "engine_error": self.engine_error,
            "pages_total": self.pages_total,
            "pages_text": self.pages_text,
            "pages_ocr": self.pages_ocr,
            "pages_blank": self.pages_blank,
            "pages_failed": self.pages_failed,
            "pages_region_ocr": self.pages_region_ocr,
            "pages": self.pages,
            "avg_confidence": (
                round(self.avg_confidence, 4) if self.avg_confidence is not None else None
            ),
            "elapsed_seconds": self.elapsed_seconds,
        }

    def warnings(self) -> list[str]:
        """生成面向用户的诊断提示。"""
        result: list[str] = []
        if self.pages_ocr:
            if self.mode == "off":
                result.append(
                    f"检测到 {len(self.pages_ocr)} 个页面需要 OCR"
                    f"（第 {_fmt_pages(self.pages_ocr)} 页的扫描内容或图片），"
                    f"OCR 已关闭（OCR_MODE=off），这些内容未入库"
                )
            elif self.engine_error:
                result.append(
                    f"检测到 {len(self.pages_ocr)} 个页面需要 OCR"
                    f"（第 {_fmt_pages(self.pages_ocr)} 页的扫描内容或图片），"
                    f"但 OCR 引擎不可用，这些内容未入库"
                )
            elif self.used:
                whole_ok = [
                    page_no
                    for page_no in self.pages_ocr
                    if page_no not in self.pages_region_ocr
                    and page_no not in self.pages_failed
                ]
                if whole_ok:
                    if self.mode == "force":
                        result.append(
                            f"第 {_fmt_pages(whole_ok)} 页含图片，已强制重新 OCR"
                        )
                    else:
                        result.append(
                            f"第 {_fmt_pages(whole_ok)} 页为扫描页，已通过 OCR 识别"
                        )
                if self.pages_region_ocr:
                    result.append(
                        f"第 {_fmt_pages(self.pages_region_ocr)} 页中的图片"
                        f"已通过 OCR 识别"
                    )
            else:
                result.append(
                    f"检测到 {len(self.pages_ocr)} 个页面需要 OCR"
                    f"（第 {_fmt_pages(self.pages_ocr)} 页的扫描内容或图片），"
                    f"但未识别出有效文本，这些内容未入库"
                )
        if self.pages_failed:
            result.append(
                f"第 {_fmt_pages(self.pages_failed)} 页的扫描内容或图片区域"
                f"未识别出有效文本，已跳过"
            )
        if self.pages_blank:
            result.append(
                f"第 {_fmt_pages(self.pages_blank)} 页无内容（空白页），已跳过"
            )
        return result


def extract_markdown(file_path: str | Path, cfg: OcrConfig) -> tuple[str, OcrReport]:
    """提取 PDF 文本层，并对扫描页做 OCR，返回 (Markdown, OcrReport)。

    Args:
        file_path: PDF 文件路径。
        cfg: OCR 配置。

    Returns:
        ``(markdown, report)``；``markdown`` 为按页序拼接后的文本，
        文本页保留 pymupdf4llm 的 Markdown 标题，扫描页用
        ``## 第 N 页（OCR）`` 包装识别文本。

    Raises:
        PDFParseError: 文件无法打开、被加密、为空，或提取结果无有效文本。
    """
    path = Path(file_path)
    started = time.perf_counter()

    if not path.is_file():
        raise PDFParseError(f"文件不存在：{path}")

    try:
        data = path.read_bytes()
    except OSError as exc:
        logger.warning("无法读取 PDF：%s（%s: %s）", path, type(exc).__name__, exc)
        raise PDFParseError("无法读取 PDF 文件") from exc

    document = open_pdf(data)
    try:
        return _extract(document, cfg, started)
    finally:
        if not document.is_closed:
            document.close()


def _extract(
    document: pymupdf.Document,
    cfg: OcrConfig,
    started: float,
) -> tuple[str, OcrReport]:
    total = document.page_count

    # 1) 纯文本层提取（关闭内置 OCR，避免与显式 OCR 重复）
    try:
        page_chunks = pymupdf4llm.to_markdown(
            document, page_chunks=True, use_ocr=False
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("PDF 版面解析异常")
        raise PDFParseError("PDF 内容解析失败，文件可能已损坏") from exc

    text_layer_by_page: dict[int, str] = {}
    if isinstance(page_chunks, list):
        for chunk in page_chunks:
            if not isinstance(chunk, dict):
                continue
            meta = chunk.get("metadata") or {}
            page_no = meta.get("page_number")
            if isinstance(page_no, int):
                text_layer_by_page[page_no] = str(chunk.get("text") or "")

    # 2) 逐页诊断
    page_kinds: dict[int, str] = {}   # page_no -> text | scan | blank
    page_details: list[dict] = []
    pages_text: list[int] = []
    pages_scan: list[int] = []
    pages_blank: list[int] = []
    image_rects_by_page: dict[int, list[pymupdf.Rect]] = {}
    page_area_by_page: dict[int, float] = {}

    for index, page in enumerate(document):
        page_no = index + 1
        text_chars = len(page.get_text("text").strip())
        image_rects, image_count, image_area_ratio = _page_image_regions(page)
        image_rects_by_page[page_no] = image_rects
        page_area_by_page[page_no] = page.rect.get_area()

        # 图片主导页：即使有少量页眉/页脚/页码文本，也应当整页 OCR。
        # 否则纯扫描件只要带一行页眉就会被误判为文本页，图片正文全部丢失。
        image_dominant = (
            image_count > 0
            and image_area_ratio >= cfg.image_area_ratio
            and text_chars < cfg.image_max_text_chars
        )

        if text_chars >= cfg.min_text_chars and not image_dominant:
            kind = "text"
        elif image_count == 0:
            kind = "blank"
        else:
            kind = "scan"

        page_kinds[page_no] = kind
        if kind == "text":
            pages_text.append(page_no)
        elif kind == "scan":
            pages_scan.append(page_no)
        else:
            pages_blank.append(page_no)

        page_details.append(
            {
                "page_no": page_no,
                "kind": kind,
                "text_chars": text_chars,
                "image_count": image_count,
                "image_area_ratio": round(image_area_ratio, 4),
                "needs_ocr": False,
                "ocr_scope": "none",
            }
        )

    # 3) 决定 OCR 范围：
    # - scan 页：整页 OCR；
    # - 文本页中的大图：只 OCR 图片区域，识别结果追加到页面文本；
    # - force：所有含图页整页重新 OCR。
    image_pages = [
        detail["page_no"] for detail in page_details if detail["image_count"] > 0
    ]
    region_candidates: dict[int, list[pymupdf.Rect]] = {}
    if cfg.mode != "force":
        for page_no in pages_text:
            page_area = page_area_by_page.get(page_no, 0.0)
            if page_area <= 0:
                continue
            rects = [
                rect
                for rect in image_rects_by_page.get(page_no, [])
                if (rect.width * rect.height) / page_area
                >= cfg.image_region_min_area_ratio
            ]
            if rects:
                region_candidates[page_no] = rects

    if cfg.mode == "force":
        needs_ocr = image_pages
        whole_pages = set(image_pages)
        region_pages: set[int] = set()
    else:  # auto / off
        needs_ocr = sorted(set(pages_scan) | set(region_candidates))
        whole_pages = set(pages_scan)
        region_pages = set(region_candidates)

    for detail in page_details:
        page_no = detail["page_no"]
        detail["needs_ocr"] = page_no in needs_ocr
        if page_no in whole_pages:
            detail["ocr_scope"] = "page"
        elif page_no in region_pages:
            detail["ocr_scope"] = "images"
        else:
            detail["ocr_scope"] = "none"

    if cfg.mode != "off" and len(needs_ocr) > cfg.max_pages:
        raise PDFParseError(
            f"需要 OCR 的页面过多（{len(needs_ocr)} 页），"
            f"超过上限 {cfg.max_pages} 页，请拆分文档后重新上传"
        )

    # 4) 需要时构建引擎并执行 OCR
    engine: OcrEngine | None = None
    engine_error: str | None = None
    whole_text_by_page: dict[int, str] = {}
    region_text_by_page: dict[int, list[str]] = {}
    confidences: list[float] = []
    pages_failed: list[int] = []

    if cfg.mode != "off" and needs_ocr:
        engine = _build_engine(cfg.engine)
        if engine is None:
            engine_error = (
                f"OCR 引擎未安装或初始化失败（{cfg.engine}，"
                "请安装 rapidocr-onnxruntime）"
            )
            logger.warning("OCR 引擎不可用，跳过 %d 个 OCR 页", len(needs_ocr))
        else:
            # 串行执行识别：RapidOCR 模型不是线程安全的，也避免并发上传
            # 同时占用大量 CPU/内存。单文档内部本来就按页顺序处理。
            with _ocr_run_lock:
                for page_no in needs_ocr:
                    _check_timeout(started, cfg)
                    page = document[page_no - 1]

                    if page_no in whole_pages:
                        try:
                            text, page_conf = _ocr_page(page, engine, cfg)
                        except Exception as exc:  # noqa: BLE001
                            pages_failed.append(page_no)
                            logger.warning(
                                "第 %d 页整页 OCR 失败（%s: %s）",
                                page_no,
                                type(exc).__name__,
                                exc,
                            )
                            continue

                        if page_conf is not None:
                            confidences.extend(page_conf)
                        if text.strip():
                            whole_text_by_page[page_no] = text.strip()
                        else:
                            pages_failed.append(page_no)
                        continue

                    # 文本页中的图片区域 OCR
                    texts: list[str] = []
                    for rect in region_candidates.get(page_no, []):
                        _check_timeout(started, cfg)
                        try:
                            text, region_conf = _ocr_page(
                                page, engine, cfg, clip=rect
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "第 %d 页图片区域 OCR 失败（%s: %s）",
                                page_no,
                                type(exc).__name__,
                                exc,
                            )
                            continue

                        if region_conf is not None:
                            confidences.extend(region_conf)
                        if text.strip():
                            texts.append(text.strip())

                    if texts:
                        region_text_by_page[page_no] = texts
                    else:
                        pages_failed.append(page_no)

    # 5) 按页序合并
    parts: list[str] = []
    page_spans: list[PageSpan] = []
    cursor = 0

    def append_page(page: int, text: str, kind: str) -> None:
        nonlocal cursor
        if not text.strip():
            return
        if parts:
            cursor += 2  # 与下方两个换行符的分隔保持一致
        parts.append(text.strip())
        page_spans.append(PageSpan(page, cursor, cursor + len(parts[-1]), kind))
        cursor += len(parts[-1])

    for page_no in range(1, total + 1):
        if page_no in whole_text_by_page:
            heading = OCR_PAGE_HEADING_TEMPLATE.format(page_no=page_no)
            append_page(page_no, heading + "\n\n" + whole_text_by_page[page_no], "ocr")
            continue

        kind = page_kinds.get(page_no, "blank")
        if kind == "text":
            md = text_layer_by_page.get(page_no, "").strip()
            if not md:
                # 版面解析偶发丢页时兜底用原始文本层
                md = document[page_no - 1].get_text("text").strip()
            # 把文本页中图片区域的 OCR 文本追加到页面文本之后，
            # 不替换原文本，避免对数字文档重复识别正文。
            region_texts = region_text_by_page.get(page_no)
            if region_texts:
                blocks = [
                    f"[图片 {index} OCR]\n{text}"
                    for index, text in enumerate(region_texts, start=1)
                ]
                md = "\n\n".join([md, *blocks])
            append_page(page_no, md, "mixed" if region_texts else "text")
        # blank 页跳过

    markdown = "\n\n".join(parts).strip()

    if not markdown:
        if engine_error and (pages_scan or region_candidates):
            raise PDFParseError(
                "未能从 PDF 中提取到文本；检测到扫描页或大图但 OCR 引擎不可用，"
                "请安装 OCR 引擎或先做 OCR 再上传"
            )
        raise PDFParseError(
            "未能从 PDF 中提取到文本；如果这是扫描件，请先做 OCR 再上传"
        )

    avg_conf = (sum(confidences) / len(confidences)) if confidences else None
    report = OcrReport(
        used=(
            engine is not None
            and bool(whole_text_by_page or region_text_by_page)
        ),
        engine=(engine.name if engine is not None else None),
        engine_error=engine_error,
        pages_total=total,
        mode=cfg.mode,
        pages_text=pages_text,
        pages_ocr=needs_ocr,
        pages_blank=pages_blank,
        pages_failed=pages_failed,
        pages_region_ocr=sorted(region_text_by_page),
        pages=page_details,
        page_spans=page_spans,
        avg_confidence=avg_conf,
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )
    return markdown, report


def _build_engine(name: str) -> OcrEngine | None:
    """构建并缓存 OCR 引擎；失败返回 None（由调用方走降级路径）。"""
    if name != "rapidocr":
        logger.warning("不支持的 OCR 引擎：%s", name)
        return None

    with _engine_lock:
        cached = _engine_cache.get(name)
        if cached is not None:
            return cached

        try:
            engine: OcrEngine = RapidOcrEngine()
        except Exception as exc:  # noqa: BLE001 - 缺依赖/模型加载失败等
            logger.warning(
                "OCR 引擎初始化失败：%s（%s: %s）",
                name,
                type(exc).__name__,
                exc,
            )
            return None

        _engine_cache[name] = engine
        logger.info("OCR 引擎已就绪：%s", name)
        return engine


def _page_image_regions(
    page: pymupdf.Page,
) -> tuple[list[pymupdf.Rect], int, float]:
    """返回页面图片区域、图片数量与图片覆盖面积比例。

    使用 ``get_image_info()`` 而不是 ``get_images()``，后者只统计 XObject，
    对 inline image 或某些扫描件布局会漏报。返回的 ``Rect`` 用于文本页中
    的“图片区域 OCR”，避免把整页正文重复识别一遍。
    """
    try:
        infos = page.get_image_info()
    except Exception:  # noqa: BLE001 - 极端 PDF 结构下回退到 XObject 统计
        return [], len(page.get_images()), 0.0

    if not infos:
        # get_image_info() 偶尔拿不到显示列表中的图片，但 XObject 仍存在；
        # 此时至少让页面进入扫描页候选，避免被误判为空白页。
        return [], len(page.get_images()), 0.0

    page_area = page.rect.get_area()
    if page_area <= 0:
        return [], len(infos), 0.0

    rects: list[pymupdf.Rect] = []
    covered = 0.0
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        try:
            rect = pymupdf.Rect(bbox) & page.rect
        except Exception:  # noqa: BLE001 - 单个异常 bbox 不影响整页统计
            continue
        if rect.width > 0 and rect.height > 0:
            rects.append(rect)
            covered += rect.width * rect.height

    return rects, len(infos), min(covered / page_area, 1.0)


def _check_timeout(started: float, cfg: OcrConfig) -> None:
    """在每页/每个图片区域 OCR 前检查总时长上限。"""
    if time.perf_counter() - started > cfg.timeout_seconds:
        raise PDFParseError("OCR 处理超时，请拆分文档或调大 OCR_TIMEOUT_SECONDS")


def _ocr_page(
    page: pymupdf.Page,
    engine: OcrEngine,
    cfg: OcrConfig,
    clip: pymupdf.Rect | None = None,
) -> tuple[str, list[float]]:
    """渲染单页或图片区域为 PNG 并 OCR，返回 (文本, 各置信度列表)。"""
    pix = page.get_pixmap(
        dpi=cfg.dpi,
        colorspace=pymupdf.csRGB,
        alpha=False,
        clip=clip,
    )
    image_bytes = pix.tobytes("png")

    lines = engine.recognize(image_bytes, list(cfg.languages))
    kept = [ln for ln in lines if ln.confidence >= cfg.min_confidence]
    # 按阅读顺序排序：先自上而下，再自左而右
    kept.sort(key=lambda ln: (round(ln.y0, 1), ln.x0))

    text_lines = [ln.text.strip() for ln in kept if ln.text.strip()]
    confidences = [ln.confidence for ln in kept]
    return "\n".join(text_lines), confidences


def _parse_rapidocr_result(result: object) -> list[OcrLine]:
    """兼容 rapidocr-onnxruntime 新旧两种返回格式。"""
    if result is None:
        return []

    # 旧版返回 (result, elapse) 二元组
    if isinstance(result, tuple):
        if len(result) >= 1:
            result = result[0]
        else:
            return []
        if result is None:
            return []

    # 新版返回 RapidOCROutput 对象（带 boxes/txts/scores 属性）
    if hasattr(result, "boxes") and hasattr(result, "txts"):
        boxes = getattr(result, "boxes")
        txts = getattr(result, "txts")
        scores = getattr(result, "scores", None)
        items = []
        for i, text in enumerate(txts):
            score = scores[i] if scores is not None and i < len(scores) else 1.0
            box = boxes[i] if i < len(boxes) else None
            items.append((box, text, score))
        return [_coerce_line(box, text, score) for box, text, score in items]

    # 旧版返回 list[ [box, text, score], ... ]
    if isinstance(result, (list, tuple)):
        lines: list[OcrLine] = []
        for item in result:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            box = item[0]
            text = item[1]
            score = item[2] if len(item) > 2 else 1.0
            lines.append(_coerce_line(box, text, score))
        return lines

    return []


def _coerce_line(box: object, text: object, score: object) -> OcrLine:
    """把引擎返回的一行解析为 OcrLine，非法值回退为安全默认。"""
    try:
        conf = float(score)
    except (TypeError, ValueError):
        conf = 1.0

    x0 = y0 = x1 = y1 = 0.0
    try:
        pts = list(box)  # 四边形四个顶点
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    except Exception:  # noqa: BLE001 - box 缺失/格式异常时不影响其它行
        pass

    return OcrLine(text=str(text), confidence=conf, x0=x0, y0=y0, x1=x1, y1=y1)


def _fmt_pages(page_numbers: list[int]) -> str:
    """把页号列表压缩为如 ``3-5、8`` 的紧凑形式。"""
    if not page_numbers:
        return ""
    sorted_pages = sorted(page_numbers)
    ranges: list[str] = []
    start = prev = sorted_pages[0]
    for n in sorted_pages[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = n
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return "、".join(ranges)


__all__ = [
    "OcrConfig",
    "OcrEngine",
    "OcrLine",
    "OcrReport",
    "RapidOcrEngine",
    "extract_markdown",
]
