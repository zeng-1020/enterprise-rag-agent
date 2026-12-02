"""诊断 PDF 的页级文本/图片分类与 OCR 结果。

用法（在项目根目录执行）：
    .venv\\Scripts\\python.exe scripts\\pdf_ocr_diagnose.py "C:\\path\\scan.pdf"
    .venv\\Scripts\\python.exe scripts\\pdf_ocr_diagnose.py "C:\\path\\scan.pdf" --mode force

输出：
- 每页的 kind（text/scan/blank）、文本字符数、图片数、图片面积占比、是否送入 OCR；
- OCR 使用情况、失败页、平均置信度；
- 提取出的 Markdown 预览。

该脚本只读取本地文件，不写入 Qdrant，适合排查“扫描件上传后没有内容”的问题。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.ocr import OcrConfig, extract_markdown  # noqa: E402
from app.core.pdf_parser import PDFParseError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="诊断 PDF 页级分类与 OCR 结果")
    parser.add_argument("pdf", help="PDF 文件路径")
    parser.add_argument(
        "--mode",
        choices=("off", "auto", "force"),
        default="auto",
        help="off=只诊断，auto=识别扫描页，force=重新识别所有含图页",
    )
    parser.add_argument("--dpi", type=int, default=200, help="OCR 渲染 DPI")
    parser.add_argument(
        "--min-confidence", type=float, default=0.5, help="OCR 最低置信度"
    )
    parser.add_argument("--max-pages", type=int, default=50, help="OCR 页数上限")
    parser.add_argument("--preview", type=int, default=800, help="Markdown 预览字符数")
    args = parser.parse_args()

    cfg = OcrConfig(
        mode=args.mode,
        dpi=args.dpi,
        min_confidence=args.min_confidence,
        max_pages=args.max_pages,
    )

    try:
        markdown, report = extract_markdown(args.pdf, cfg)
    except PDFParseError as exc:
        print(f"解析失败：{exc}")
        return 1

    print(f"文件：{args.pdf}")
    print(f"总页数：{report.pages_total}  OCR 模式：{report.mode}")
    print(
        "页号\t类型\t文本字符\t图片数\t图片面积占比\tOCR范围"
    )
    for page in report.pages:
        print(
            f"{page['page_no']}\t{page['kind']}\t{page['text_chars']}\t"
            f"{page['image_count']}\t{page['image_area_ratio']}\t"
            f"{page.get('ocr_scope', 'none')}"
        )

    print()
    print("OCR 页：", report.pages_ocr or "无")
    print("其中图片区域 OCR 页：", report.pages_region_ocr or "无")
    print("失败页：", report.pages_failed or "无")
    print("引擎：", report.engine or "未使用", "| used =", report.used)
    if report.avg_confidence is not None:
        print("平均置信度：", round(report.avg_confidence, 4))
    print("耗时：", report.elapsed_seconds, "秒")
    print("警告：")
    for warning in report.warnings() or ["无"]:
        print("  -", warning)

    print()
    preview = markdown[: max(0, args.preview)]
    print(f"Markdown 预览（前 {len(preview)} 字符）：")
    print(preview if preview else "<空>")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
