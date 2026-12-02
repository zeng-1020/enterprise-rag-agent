"""把 Qdrant 中的 dept_id 统一迁移为小写。

背景：
- ``dept_id`` 是多租户过滤字段，Qdrant 的 keyword 匹配区分大小写；
- 早期知识库数据写入了 ``HR_dept``，而员工测试账号默认部门是 ``hr_dept``，
  两者不一致会导致员工检索为空。

本脚本会：
1. 扫描集合内全部向量点的 ``dept_id``（含历史版本），列出需要转换的取值；
2. 检测“转换后与现有小写部门冲突”的情况（同一 doc_id 出现两份有效版本）；
3. 预览通过后使用 ``--apply`` 批量改写 payload，不改变向量与点 ID；
4. 迁移完成后提示重启 FastAPI，以清空进程内的 BM25 缓存。

用法：
    .\\.venv\\Scripts\\python.exe scripts\\normalize_dept_ids.py
    .\\.venv\\Scripts\\python.exe scripts\\normalize_dept_ids.py --apply
    .\\.venv\\Scripts\\python.exe scripts\\normalize_dept_ids.py --collection rag_smoke_chunks --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import FieldCondition, Filter, MatchValue  # noqa: E402

from app.config import settings  # noqa: E402

SCAN_PAGE_SIZE = 256


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def _make_client() -> QdrantClient:
    api_key = (
        settings.qdrant_api_key.get_secret_value()
        if settings.qdrant_api_key
        else None
    )
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key or None,
        timeout=settings.qdrant_timeout,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )


def _scan(client: QdrantClient, collection: str) -> tuple[Counter[str], set[tuple[str, str]]]:
    """返回 dept_id 点数统计，以及 (dept_id, doc_id) 的有效文档集合。"""
    counts: Counter[str] = Counter()
    active_documents: set[tuple[str, str]] = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=SCAN_PAGE_SIZE,
            offset=offset,
            with_payload=["dept_id", "doc_id", "is_active"],
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            dept_id = payload.get("dept_id")
            if not isinstance(dept_id, str):
                continue
            counts[dept_id] += 1

            doc_id = payload.get("doc_id")
            if payload.get("is_active") is True and isinstance(doc_id, str):
                active_documents.add((dept_id, doc_id))

        if offset is None:
            break

    return counts, active_documents


def _find_collisions(
    active_documents: set[tuple[str, str]],
) -> dict[tuple[str, str], set[str]]:
    """找出转换为小写后会合并到一起的 (部门, 文档)。

    例如集合里同时存在 ``HR_dept/手册.pdf`` 与 ``hr_dept/手册.pdf``，
    统一大小写后同一文档会出现两份有效版本，检索结果会重复。
    """
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for dept_id, doc_id in active_documents:
        groups[(dept_id.strip().lower(), doc_id)].add(dept_id)

    return {key: values for key, values in groups.items() if len(values) > 1}


def main() -> int:
    _configure_stdout()

    parser = argparse.ArgumentParser(description="把 Qdrant 中的 dept_id 统一为小写")
    parser.add_argument(
        "--collection",
        default=f"{settings.qdrant_collection_prefix}_chunks",
        help="Qdrant 集合名，默认读取 QDRANT_COLLECTION_PREFIX 对应的主集合",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="真正执行迁移；不传时只预览",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="存在大小写合并冲突时仍然执行（可能产生重复有效版本）",
    )
    args = parser.parse_args()

    collection = args.collection.strip()
    if not collection:
        print("[FAIL] 集合名不能为空")
        return 2

    client = _make_client()
    if not client.collection_exists(collection):
        print(f"[FAIL] 集合不存在：{collection}")
        return 2

    counts, active_documents = _scan(client, collection)
    if not counts:
        print(f"[INFO] 集合 {collection} 中没有 dept_id 数据")
        return 0

    mappings: dict[str, str] = {}
    invalid: list[str] = []
    for dept_id in sorted(counts):
        normalized = dept_id.strip().lower()
        if not normalized:
            invalid.append(dept_id)
            continue
        if normalized != dept_id:
            mappings[dept_id] = normalized

    print("=" * 72)
    print(f"集合：{collection}")
    print(f"扫描到 {sum(counts.values())} 个点，共 {len(counts)} 种 dept_id")
    print("-" * 72)

    for dept_id, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        normalized = dept_id.strip().lower()
        marker = "  ->  " + normalized if normalized != dept_id else ""
        print(f"  {dept_id!r:>24}  {count:>6} 点{marker}")

    if invalid:
        print(f"[WARN] 以下 dept_id 为空或仅含空白，脚本不会修改：{invalid!r}")

    if not mappings:
        print("-" * 72)
        print("[PASS] 所有 dept_id 已是小写，无需迁移")
        return 0

    collisions = _find_collisions(active_documents)
    if collisions:
        print("-" * 72)
        print("[WARN] 检测到统一大小写后会重复的文档（将出现两份有效版本）：")
        for (dept_id, doc_id), sources in list(collisions.items())[:20]:
            print(f"  {dept_id} / {doc_id} <- {sorted(sources)}")
        if len(collisions) > 20:
            print(f"  …… 另有 {len(collisions) - 20} 条")
        if not args.force:
            print("[ABORT] 请先删除或迁移重复文档，确认后再执行；如明确接受重复可加 --force")
            return 1
        print("[WARN] 已指定 --force，将继续执行")

    print("-" * 72)
    for old, new in mappings.items():
        print(f"  {old!r} -> {new!r}（{counts[old]} 点）")

    if not args.apply:
        print("-" * 72)
        print("[DRY-RUN] 未修改任何数据；确认无误后加 --apply 执行")
        return 0

    print("-" * 72)
    for old, new in mappings.items():
        print(f"正在迁移 {old!r} -> {new!r} …")
        client.set_payload(
            collection_name=collection,
            payload={"dept_id": new},
            points=Filter(
                must=[
                    FieldCondition(
                        key="dept_id",
                        match=MatchValue(value=old),
                    )
                ]
            ),
            wait=True,
        )

    # 迁移后复核：不应再存在非小写 dept_id
    verify_counts, _ = _scan(client, collection)
    remaining = {
        dept_id: count
        for dept_id, count in verify_counts.items()
        if dept_id != dept_id.strip().lower()
    }

    print("-" * 72)
    if remaining:
        print(f"[FAIL] 迁移后仍存在非小写部门：{remaining}")
        return 1

    print("[PASS] 迁移完成；当前部门：")
    for dept_id, count in sorted(
        verify_counts.items(), key=lambda item: (-item[1], item[0])
    ):
        print(f"  {dept_id!r}: {count} 点")
    print("-" * 72)
    print("请重启 FastAPI（.\\scripts\\restart.ps1 -SkipQdrant）以清空 BM25 缓存")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
