"""混合检索冒烟：验证向量 + BM25 + RRF + Rerank 的召回、隔离与降级。

检查项：
1. 向量检索可用，且能返回结果；
2. BM25 索引可构建，关键词查询能命中；
3. 混合检索结果数不超过 FINAL_TOP_K，score 降序，text 非空；
4. 结果全部属于请求的 dept_id（租户隔离）；
5. 不存在的部门返回空列表；
6. RRF 融合逻辑正确（本地构造数据，不访问网络）：
   多路去重、同一分块分数累加、按融合分数降序；
7. Rerank 客户端解析正确（本地 mock，不访问网络）：
   正常响应按分数降序并截断，异常响应降级返回 None；
8. 打印当前 Rerank 是否启用（未配置 RERANK_API_KEY 时使用 RRF 排序）。

前提：服务依赖（Qdrant、Embedding）可用，知识库中已有可命中的文档。
用法：
    .\\.venv\\Scripts\\python.exe scripts\\hybrid_smoke.py
    .\\.venv\\Scripts\\python.exe scripts\\hybrid_smoke.py --dept-id 法务部 --query "合同审批流程"
    .\\.venv\\Scripts\\python.exe scripts\\hybrid_smoke.py --local-only
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# .env 位于项目根目录，统一以根目录为工作目录，避免从其他目录执行时读不到配置
os.chdir(ROOT)

from app.config import settings  # noqa: E402
from app.core.bm25 import BM25Index  # noqa: E402
from app.core.hybrid import hybrid_search, parent_context_text, rrf_fuse  # noqa: E402
from app.core.rerank import RerankClient, get_rerank_client  # noqa: E402
from app.core.retriever import get_retriever  # noqa: E402

Check = tuple[str, bool, str]


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def _preview(text: str, limit: int = 36) -> str:
    return text.replace("\n", " ")[:limit]


def _check_rrf() -> list[Check]:
    """本地验证 RRF 去重、分数累加与降序排序。"""
    a = {"dept_id": "d", "doc_id": "1", "parent_id": "p1", "text": "alpha"}
    b = {"dept_id": "d", "doc_id": "2", "parent_id": "p2", "text": "beta"}
    c = {"dept_id": "d", "doc_id": "3", "parent_id": "p3", "text": "gamma"}

    fused = rrf_fuse([[a, b, c], [c, a, b]], k=60)
    repeated = rrf_fuse([[a, a, b, c], [c, a, b]], k=60)
    scores = [item["score"] for item in fused]

    return [
        (
            "RRF：多路结果按分块去重",
            len(fused) == 3,
            f"实际 {len(fused)} 条",
        ),
        (
            "RRF：同一分块分数累加后重排",
            [item["doc_id"] for item in fused] == ["1", "3", "2"],
            f"实际顺序 {[item['doc_id'] for item in fused]}",
        ),
        (
            "RRF：融合分数降序",
            scores == sorted(scores, reverse=True),
            f"实际分数 {scores}",
        ),
        (
            "RRF：结果携带 rrf_score",
            all("rrf_score" in item for item in fused),
            "",
        ),
        ("RRF：单路重复子块只计一次排名", repeated == fused, ""),
    ]


def _check_bm25() -> list[Check]:
    single = BM25Index([{"text": "唯一流程编号 A123"}])
    index = BM25Index([{"text": "合同编号 A123"}, {"text": "合同编号 B456"}])
    exact = index.search("Ａ１２３ A123")
    return [
        ("BM25：单分块知识库也能精确命中", bool(single.search("A123")), ""),
        ("BM25：全库共有词仍然可以命中", len(index.search("合同")) == 2, ""),
        (
            "BM25：全角编号、大小写与重复查询词归一",
            [item["text"] for item in exact] == ["合同编号 A123"]
            and exact == index.search("a123"),
            f"实际 {exact}",
        ),
        ("BM25：完全无匹配的关键词返回空列表", not index.search("C789"), ""),
    ]


class _FakeResponse:
    def __init__(self, body: Any) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._body


def _chunk(doc_id: str, text: str) -> dict[str, Any]:
    return {
        "dept_id": "d",
        "doc_id": doc_id,
        "parent_id": f"parent-{doc_id}",
        "text": text,
    }


def _check_hybrid_orchestration() -> list[Check]:
    """本地 mock 召回与精排，验证混合检索的编排与降级逻辑。"""
    import app.core.hybrid as hybrid_module

    a = _chunk("a", "alpha")
    b = _chunk("b", "beta")
    c = _chunk("c", "gamma")
    sibling = dict(a, text="alpha continuation")
    different_document = dict(b, parent_id=a["parent_id"])
    legacy = {"dept_id": "d", "doc_id": "old", "text": "old child"}

    class FakeRetriever:
        def __init__(
            self,
            *,
            vector_results: list[dict[str, Any]] | None = None,
            bm25_results: list[dict[str, Any]] | None = None,
            vector_error: bool = False,
            bm25_error: bool = False,
        ) -> None:
            self._vector = vector_results or []
            self._bm25 = bm25_results or []
            self._vector_error = vector_error
            self._bm25_error = bm25_error

        def view_revision(self, dept_id: str) -> int:
            return 0

        def search(self, query: str, dept_id: str, top_k: int) -> list[dict[str, Any]]:
            if self._vector_error:
                raise RuntimeError("mock vector failure")
            return list(self._vector)

        def bm25_search(
            self, query: str, dept_id: str, top_k: int
        ) -> list[dict[str, Any]]:
            if self._bm25_error:
                raise RuntimeError("mock bm25 failure")
            return list(self._bm25)

    class FakeReranker:
        def __init__(
            self,
            *,
            enabled: bool = True,
            scores: list[tuple[int, float]] | None = None,
        ) -> None:
            self.enabled = enabled
            self.scores = scores
            self.documents: list[str] | None = None
            self.top_n = 0

        def rerank(
            self, query: str, documents: list[str], top_n: int
        ) -> list[tuple[int, float]] | None:
            self.documents = list(documents)
            self.top_n = top_n
            return self.scores[:top_n] if self.scores else None

    original_retriever = hybrid_module.get_retriever
    original_rerank = hybrid_module.get_rerank_client
    checks: list[Check] = []

    def run(
        retriever: FakeRetriever,
        reranker: FakeReranker,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        hybrid_module.get_retriever = lambda: retriever  # type: ignore[assignment]
        hybrid_module.get_rerank_client = lambda: reranker  # type: ignore[assignment]
        try:
            return hybrid_search("query", "d", top_k)
        finally:
            hybrid_module.get_retriever = original_retriever  # type: ignore[assignment]
            hybrid_module.get_rerank_client = original_rerank  # type: ignore[assignment]

    # 场景 1：两路召回 + 精排，结果按精排分数排序并携带两种分数
    reranker = FakeReranker(scores=[(1, 0.99), (2, 0.5), (0, 0.1)])
    results = run(FakeRetriever(vector_results=[a, b, c], bm25_results=[c]), reranker, top_k=3)
    checks.extend(
        [
            (
                "混合检索：精排结果按 rerank 分数重排",
                [item["doc_id"] for item in results] == ["a", "b", "c"],
                f"实际 {[item['doc_id'] for item in results]}",
            ),
            (
                "混合检索：精排结果同时保留 rerank_score / rrf_score",
                all(
                    "rerank_score" in item and "rrf_score" in item
                    for item in results
                )
                and all(item["score"] == item["rerank_score"] for item in results),
                f"实际 {[(i.get('score'), i.get('rerank_score'), i.get('rrf_score')) for i in results]}",
            ),
            (
                "混合检索：送入精排的文档为融合后的候选顺序",
                reranker.documents == ["gamma", "alpha", "beta"],
                f"实际 {reranker.documents}",
            ),
        ]
    )

    # 场景 2：向量链路异常时，BM25 结果兜底
    results = run(
        FakeRetriever(bm25_results=[b], vector_error=True),
        FakeReranker(enabled=False),
    )
    checks.append(
        (
            "混合检索：向量失败时 BM25 兜底",
            [item["doc_id"] for item in results] == ["b"],
            f"实际 {[item['doc_id'] for item in results]}",
        )
    )

    # 场景 3：BM25 链路异常时，向量结果兜底
    results = run(
        FakeRetriever(vector_results=[a], bm25_error=True),
        FakeReranker(enabled=False),
    )
    checks.append(
        (
            "混合检索：BM25 失败时向量兜底",
            [item["doc_id"] for item in results] == ["a"],
            f"实际 {[item['doc_id'] for item in results]}",
        )
    )

    # 场景 4：存在候选但精排返回 None 时，回退到 RRF 顺序
    results = run(
        FakeRetriever(vector_results=[a, b], bm25_results=[a]),
        FakeReranker(),
        top_k=2,
    )
    checks.append(
        (
            "混合检索：精排失败时回退 RRF 顺序",
            [item["doc_id"] for item in results] == ["a", "b"]
            and all("rerank_score" not in item for item in results),
            f"实际 {[(i['doc_id'], i.get('rerank_score')) for i in results]}",
        )
    )

    # 同一父块的子块靠前时，后面的父块仍可占用剩余名额。
    blank = {"dept_id": "d", "doc_id": "blank", "text": "   "}
    retriever = FakeRetriever(
        vector_results=[a, blank, sibling, different_document, legacy]
    )
    results = run(retriever, FakeReranker(enabled=False), top_k=3)
    checks.append(
        (
            "混合检索：同父块合并，跨文档的同名父块及历史子块可保留",
            [item["doc_id"] for item in results] == ["a", "b", "old"]
            and parent_context_text(results[-1]) == "old child",
            f"实际 {results}",
        )
    )
    reranker = FakeReranker(scores=[(1, 0.99), (0, 0.9), (2, 0.8), (3, 0.7)])
    results = run(retriever, reranker, top_k=2)
    checks.append(
        (
            "混合检索：精排保留每个父块得分最高的子块",
            reranker.top_n == 3
            and [item["text"] for item in results] == ["alpha continuation", "beta"],
            f"实际请求 {reranker.top_n} 条，返回 {results}",
        )
    )
    results = run(retriever, FakeReranker(scores=[(1, 0.99), (0, 0.9)]), top_k=2)
    checks.append(
        (
            "混合检索：精排结果不足时回退到完整的 RRF 父块排序",
            [item["text"] for item in results] == ["alpha", "beta"]
            and all("rerank_score" not in item for item in results),
            f"实际 {results}",
        )
    )

    return checks


def _check_rerank() -> list[Check]:
    """本地 mock HTTP，验证 Rerank 响应解析与异常降级。"""
    checks: list[Check] = []

    client = RerankClient(
        api_key="mock-key",
        base_url="http://mock.local/v1",
        model="mock-reranker",
    )
    checks.append(
        ("Rerank：配置密钥后 enabled=True", client.enabled, "")
    )

    # 正常响应：索引越界、重复索引、缺失分数都应被过滤
    body = {
        "results": [
            {"index": 0, "relevance_score": "NaN"},
            {"index": 1, "relevance_score": "Infinity"},
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.3},
            {"index": 9, "relevance_score": 99.0},  # 越界，应过滤
            {"index": 1, "score": 0.5},
            {"index": 1, "score": 0.7},  # 重复索引，只保留第一次
        ]
    }
    captured: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _FakeResponse(body)

    with patch.object(client, "_transport") as transport:
        transport.return_value.post.side_effect = fake_post
        ranked = client.rerank("query", ["doc-a", "doc-b", "doc-c"], top_n=2)

    checks.append(
        (
            "Rerank：请求地址为 {base_url}/rerank",
            captured.get("url") == "http://mock.local/v1/rerank",
            f"实际 {captured.get('url')}",
        )
    )
    checks.append(
        (
            "Rerank：正常响应按分数降序并截断",
            ranked == [(2, 0.9), (1, 0.5)],
            f"实际 {ranked}",
        )
    )

    # 请求异常：必须降级返回 None，不能抛出
    def failing_post(url: str, **kwargs: Any) -> _FakeResponse:
        raise RuntimeError("mock network error")

    with patch.object(client, "_transport") as transport:
        transport.return_value.post.side_effect = failing_post
        failed = client.rerank("query", ["doc-a", "doc-b"], top_n=2)

    checks.append(
        (
            "Rerank：请求异常时降级返回 None",
            failed is None,
            f"实际 {failed}",
        )
    )

    disabled = RerankClient(
        api_key="",
        base_url="http://mock.local/v1",
        model="mock-reranker",
    )
    checks.append(
        (
            "Rerank：未配置密钥时 disabled",
            not disabled.enabled,
            "",
        )
    )
    return checks


def _check_live(args: argparse.Namespace) -> list[Check]:
    checks: list[Check] = []
    retriever = get_retriever()

    print("=" * 72)
    print(f"部门：{args.dept_id}    查询：{args.query}")
    print(f"参数：VECTOR_TOP_K={settings.vector_top_k} "
          f"BM25_TOP_K={settings.bm25_top_k} "
          f"FINAL_TOP_K={settings.final_top_k} RRF_K={settings.rrf_k}")
    print("=" * 72)

    try:
        vector_results = retriever.search(
            query=args.query,
            dept_id=args.dept_id,
            top_k=settings.vector_top_k,
        )
        vector_error = ""
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本需要完整展示失败原因
        vector_results = []
        vector_error = f"{type(exc).__name__}: {exc}"
    print(f"[vector] 召回 {len(vector_results)} 条 {vector_error}".rstrip())

    try:
        bm25_results = retriever.bm25_search(
            query=args.query,
            dept_id=args.dept_id,
            top_k=settings.bm25_top_k,
        )
        bm25_error = ""
    except Exception as exc:  # noqa: BLE001
        bm25_results = []
        bm25_error = f"{type(exc).__name__}: {exc}"
    print(f"[bm25]   召回 {len(bm25_results)} 条 {bm25_error}".rstrip())

    for label, results in (("vector", vector_results), ("bm25", bm25_results)):
        for index, item in enumerate(results[:3], start=1):
            score = item.get("score")
            text = item.get("text") if isinstance(item.get("text"), str) else ""
            print(
                f"    {label}#{index} score={float(score):.4f} "
                f"parent={item.get('parent_id')!r} text={_preview(text)!r}"
            )

    checks.append(
        (
            "向量检索可用且非空",
            not vector_error and len(vector_results) > 0,
            vector_error or "知识库无命中，请先上传文档",
        )
    )
    checks.append(
        (
            "BM25 检索可用且非空",
            not bm25_error and len(bm25_results) > 0,
            bm25_error or "知识库无命中，请先上传文档",
        )
    )

    try:
        hybrid_results = hybrid_search(
            query=args.query,
            dept_id=args.dept_id,
        )
        hybrid_error = ""
    except Exception as exc:  # noqa: BLE001
        hybrid_results = []
        hybrid_error = f"{type(exc).__name__}: {exc}"

    rerank_enabled = get_rerank_client().enabled
    score_label = "rerank" if rerank_enabled else "rrf"
    print(
        f"[hybrid] 返回 {len(hybrid_results)} 条 "
        f"（精排 {'启用' if rerank_enabled else '未启用，使用 RRF 排序'}）"
    )
    for index, item in enumerate(hybrid_results, start=1):
        text = item.get("text") if isinstance(item.get("text"), str) else ""
        extra = (
            f" rerank={item['rerank_score']:.4f}"
            if "rerank_score" in item
            else ""
        )
        print(
            f"    hybrid#{index} score={float(item.get('score', 0)):.4f}"
            f" dept={item.get('dept_id')!r}{extra} text={_preview(text)!r}"
        )

    scores = [float(item.get("score", 0)) for item in hybrid_results]
    checks.extend(
        [
            (
                "混合检索可用且非空",
                not hybrid_error and len(hybrid_results) > 0,
                hybrid_error or "混合检索无结果",
            ),
            (
                "混合检索结果数不超过 FINAL_TOP_K",
                len(hybrid_results) <= settings.final_top_k,
                f"实际 {len(hybrid_results)} 条，上限 {settings.final_top_k}",
            ),
            (
                f"混合检索 score（{score_label}）降序",
                scores == sorted(scores, reverse=True),
                f"实际 {[round(s, 6) for s in scores]}",
            ),
            (
                "混合检索结果 text 均非空",
                all(
                    isinstance(item.get("text"), str) and item["text"]
                    for item in hybrid_results
                ),
                "",
            ),
            (
                "混合检索结果均属于请求部门（租户隔离）",
                all(item.get("dept_id") == args.dept_id for item in hybrid_results),
                "存在跨部门泄漏",
            ),
            (
                "混合检索结果携带融合分数 rrf_score",
                all("rrf_score" in item for item in hybrid_results),
                "",
            ),
        ]
    )

    missing_results = hybrid_search(
        query=args.query,
        dept_id=args.missing_dept,
    )
    checks.append(
        (
            "不存在的部门返回空结果（租户隔离）",
            missing_results == [],
            f"实际返回 {len(missing_results)} 条",
        )
    )

    try:
        with_missing_vector = retriever.search(
            query=args.query,
            dept_id=args.missing_dept,
            top_k=settings.vector_top_k,
        )
    except Exception:  # noqa: BLE001 - 向量库为空集合也可能报错，隔离检查以混合检索为准
        with_missing_vector = []
    checks.append(
        (
            "不存在的部门向量检索无结果",
            with_missing_vector == [],
            f"实际返回 {len(with_missing_vector)} 条",
        )
    )

    return checks


def main() -> int:
    _configure_stdout()

    parser = argparse.ArgumentParser(description="混合检索冒烟测试")
    parser.add_argument("--dept-id", default="hr_dept")
    parser.add_argument("--query", default="出差住宿标准是多少？")
    parser.add_argument(
        "--missing-dept",
        default="__no_such_dept__",
        help="用于验证租户隔离的空部门 ID",
    )
    parser.add_argument("--local-only", action="store_true", help="只运行离线检查")
    args = parser.parse_args()

    # 本地 mock 场景会主动制造异常，由脚本汇总检查结果。
    logging.disable(logging.CRITICAL)

    checks = [] if args.local_only else _check_live(args)
    checks.extend(_check_bm25())
    checks.extend(_check_rrf())
    checks.extend(_check_hybrid_orchestration())

    checks.extend(_check_rerank())

    print("-" * 72)
    failed = [(name, detail) for name, ok, detail in checks if not ok]
    for name, ok, detail in checks:
        suffix = f"  ({detail})" if detail and not ok else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{suffix}")
    print("-" * 72)

    if failed:
        print(f"[FAIL] {len(failed)} 项未通过")
        return 1
    print(f"[PASS] 混合检索检查全部通过（{len(checks)} 项）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
