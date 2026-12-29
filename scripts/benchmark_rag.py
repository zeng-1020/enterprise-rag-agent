"""离线企业 RAG 回归。只用合成资料、内存 Qdrant 和临时 SQLite。

运行 python scripts/benchmark_rag.py 查看证据指标，加 --api 测量回环 SSE。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import secrets
import socket
import sys
import tempfile
import uuid
from collections import Counter, defaultdict
from contextlib import chdir, closing, contextmanager
from itertools import count
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
REPLAY = "本轮为模拟回答。[1]"


class Fact(NamedTuple):
    dept: str
    doc: str
    page: int
    text: str


def dataset():
    documents = json.loads((FIXTURES / "rag_documents.json").read_text("utf-8"))
    cases = [json.loads(s) for s in (FIXTURES / "rag_cases.jsonl").read_text("utf-8").splitlines()]
    facts = {}
    for doc in documents:
        for number, page in enumerate(doc["pages"], 1):
            for key, text in page["facts"].items():
                if key in facts or not text.strip():
                    raise ValueError(f"重复或缺失事实 {key}")
                facts[key] = Fact(doc["dept_id"], doc["doc_id"], number, text)
    for field in ("id", "question"):
        if len({case[field].strip() for case in cases}) != len(cases):
            raise ValueError(f"题目字段重复 {field}")
    for case in cases:
        keys = case["evidence"]
        if (len(set(keys)) != len(keys) or case["answerable"] != bool(keys)
                or (case["type"] == "unanswerable") != (not keys)
                or not case["reference_answer"].strip()
                or any(facts[key].dept != case["dept_id"] for key in keys)
                or {facts[key].doc for key in keys} != set(case["relevant_doc_ids"])):
            raise ValueError(f"题目标注不一致 {case['id']}")
        if case["type"] == "followup" and (not case.get("standalone_question")
                or len(case["turns"]) < 2 or case["turns"][-1] != case["question"]):
            raise ValueError(f"追问上下文缺失 {case['id']}")
    return documents, cases, facts


def render(doc):
    from app.core.chunking import PageSpan

    text, spans = "", []
    for number, page in enumerate(doc["pages"], 1):
        start = len(text)
        lines = ["## " + page["title"], page.get("preamble"), *page["facts"].values()]
        text += "\n".join(filter(None, lines))
        spans.append(PageSpan(number, start, len(text), "text"))
        text += "\n\n"
    return text, spans


class CharVectors:
    """字频余弦对照组。词表只读资料正文，不读取测试题或答案。"""

    def __init__(self, texts):
        self.chars = sorted({ch for text in texts for ch in text.casefold() if ch.isalnum()})

    def embed_query(self, text):
        freq = Counter(text.casefold())
        return [float(freq[ch]) for ch in self.chars]

    def embed_texts(self, texts):
        return [self.embed_query(text) for text in texts]


@contextmanager
def offline_index(documents, workspace):
    from pydantic import SecretStr
    from qdrant_client import QdrantClient
    from app.config import settings
    from app.core import hybrid, retriever
    from app.core.chunking import process_document

    rendered = [(doc, *render(doc)) for doc in documents]
    encoder = CharVectors(text for _, text, _ in rendered)
    with closing(QdrantClient(":memory:")) as client, patch.multiple(
        settings, embedding_dim=len(encoder.chars), chunk_size=200, chunk_overlap=50,
        vector_top_k=10, bm25_top_k=10, final_top_k=5, rrf_k=60, chat_turn_timeout_seconds=10,
        llm_api_key=SecretStr(""), embedding_api_key=SecretStr(""), rerank_api_key=None,
        auth_db_path=str(workspace / "users.sqlite"), app_env="test",
        auth_admin_username="qa_admin", auth_admin_password=SecretStr(secrets.token_hex(20)),
        auth_hr_username="qa_emp", auth_hr_password=SecretStr(secrets.token_hex(20)),
        auth_hr_dept_id="people", jwt_secret_key=SecretStr(secrets.token_hex(64)),
    ):
        index = retriever.QdrantRetriever(
            collection_name="rag_benchmark", client=client, embedding_service=encoder
        )
        # 内存库按 point ID 滚动读取。固定入库顺序，消除 BM25 同分时随机 UUID 的影响。
        ids = count(1)
        with patch.object(retriever, "uuid", SimpleNamespace(uuid4=lambda: uuid.UUID(int=next(ids)))):
            for doc, text, spans in rendered:
                chunks = process_document(text, doc["dept_id"], page_spans=spans)
                index.add_documents(chunks, doc_id=doc["doc_id"], filename=doc["doc_id"] + ".md")
        with (patch.object(hybrid, "get_retriever", return_value=index),
              patch.object(hybrid, "get_rerank_client", return_value=SimpleNamespace(enabled=False))):
            yield index


def matches(fact, row, field="parent_text"):
    return (row["dept_id"] == fact.dept and row["doc_id"] == fact.doc
            and fact.text in row[field])


def index_stats(index, facts):
    rows = [row for dept in sorted({f.dept for f in facts.values()})
            for row in index._load_active_chunks(dept)]
    stats = {"facts": len(facts), "child_chunks": len(rows),
             "parents": len({row["parent_id"] for row in rows})}
    for field, prefix in (("text", ""), ("parent_text", "parent_")):
        hits = {key: [r for r in rows if matches(f, r, field)] for key, f in facts.items()}
        stats[field] = {
            "missing": [k for k, group in hits.items() if not group],
            "wrong_page": [k for k, group in hits.items() if group and not any(
                r.get(prefix + "page_start") == facts[k].page == r.get(prefix + "page_end")
                for r in group)],
        }
    return stats


def evidence_score(gold, rows):
    """分母是题目内的标注事实数。同一事实的多个命中只记一次。"""
    if not gold:
        raise ValueError("无证据题需单独计数")
    ranks = [next((n for n, row in enumerate(rows[:5], 1) if matches(f, row)), math.inf)
             for f in gold]
    return {
        "hit1": min(ranks) == 1,
        "mrr5": 1 / min(ranks),
        "recall3": mean(r <= 3 for r in ranks),
        "recall5": mean(r <= 5 for r in ranks),
        "all5": max(ranks) <= 5,
        "child_all5": all(any(matches(f, row, "text") for row in rows[:5]) for f in gold),
    }


def summarize(scores):
    return {"n": len(scores), **{key: round(mean(s[key] for s in scores), 4) for key in scores[0]}}


def percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 2)
            for p in (50, 95)} if ordered else {}


def evaluate(index, cases, facts):
    from app.config import settings
    from app.core.hybrid import hybrid_search, rank_parent_chunks

    groups, misses = defaultdict(list), defaultdict(list)
    negatives, latencies = Counter(), []
    for case in cases:
        dept, query = case["dept_id"], case["question"]
        raw = {"bm25": index.bm25_search(query, dept, settings.bm25_top_k),
               "char": index.search(query, dept, settings.vector_top_k)}
        results = {name: rank_parent_chunks(query, rows, 5, use_rerank=False)
                   for name, rows in raw.items()}
        stats = {}
        results["hybrid"] = hybrid_search(query, dept, stats=stats)
        latencies.append(stats["total_ms"])
        if stats["failed_routes"]:
            raise RuntimeError(f"检索分支失败 {case['id']}")
        if case["type"] == "followup":
            results["followup_manual"] = hybrid_search(case["standalone_question"], dept)
        if any(r["dept_id"] != dept for rows in [*raw.values(), *results.values()] for r in rows):
            raise RuntimeError(f"检索到其他部门的记录 {case['id']}")
        gold = [facts[key] for key in case["evidence"]]
        if not gold:
            negatives["n"] += 1
            for name, rows in results.items():
                negatives[name] += int(bool(rows))
            continue
        for name, rows in results.items():
            score = evidence_score(gold, rows)
            groups[name].append(score)
            if name == "hybrid":
                groups[case["type"]].append(score)
            if not score["all5"]:
                misses[name].append(case["id"])
    return {"scores": {key: summarize(rows) for key, rows in groups.items()},
            "negative_nonempty": dict(negatives), "missed_all5": dict(misses),
            "hybrid_ms": percentiles(latencies)}


class Replay:
    """固定模型输出，只用于测量框架开销和流式传输。"""

    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content="YES")

    def astream(self, messages):
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        return FakeListChatModel(responses=[REPLAY]).astream(messages)


async def frames(response):
    event, lines = "", []
    async for line in response.aiter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
        elif not line:
            if lines:
                yield event, json.loads("\n".join(lines))
            event, lines = "", []
    if event or lines:
        raise ValueError("incomplete_frame")


def validate_stream(events, request, mode="answer"):
    names = [name for name, _, _ in events]
    if "error" in names:
        raise ValueError("sse_error")
    if not names or names[0] != "status" or names[-1] != "done" or names.count("done") != 1:
        raise ValueError("event_order")
    done = events[-1][1]
    if done["timed_out"]:
        raise TimeoutError
    if any(done[key] != request[key] for key in ("thread_id", "dept_id")):
        raise ValueError("session_mismatch")
    chunks = [(data["delta"], ms) for name, data, ms in events if name == "answer" and data["delta"]]
    answer = "".join(chunk for chunk, _ in chunks)
    runs = done["retrieval_runs"]
    if len(runs) != 1 or runs[0]["failed_routes"] or done["retry_count"] != int(mode == "repeat"):
        raise ValueError("unexpected_retrieval")
    if mode in {"empty", "repeat"}:
        from app.agent.nodes import NO_EVIDENCE_REFUSAL
        if (done["is_relevant"] != "NO" or done["citations"] or done["invalid_citations"]
                or bool(runs[0]["fused_hits"]) != (mode == "repeat")
                or done["repeated_query"] != (mode == "repeat")
                or answer != NO_EVIDENCE_REFUSAL or done["citation_status"] != "none"):
            raise ValueError("refusal_" + mode)
    elif (len(chunks) < 2 or answer != REPLAY or done["is_relevant"] != "YES"
          or done["citation_status"] != "mapped" or done["invalid_citations"]
          or [c["index"] for c in done["citations"]] != [1]):
        raise ValueError("answer_or_citation")
    timing = done["timing"]
    if not 0 <= timing["first_answer_ms"] <= timing["total_ms"]:
        raise ValueError("timing")
    return {"client_status_ms": events[0][2], "client_answer_ms": chunks[0][1],
            "client_done_ms": events[-1][2], "server_answer_ms": timing["first_answer_ms"],
            "server_total_ms": timing["total_ms"], "retrieval_ms": runs[0]["total_ms"]}


async def request_chat(client, case, *, mode="answer"):
    payload = {"thread_id": uuid.uuid4().hex, "dept_id": case["dept_id"], "question": case["question"]}
    start = perf_counter()
    async with asyncio.timeout(15), client.stream("POST", "/api/chat", json=payload) as response:
        if response.status_code != 200:
            raise ValueError(f"http_{response.status_code}")
        if not response.headers.get("content-type", "").startswith("text/event-stream"):
            raise ValueError("content_type")
        events = [(name, data, (perf_counter() - start) * 1000) async for name, data in frames(response)]
    return validate_stream(events, payload, mode)


async def load_stage(client, cases, requests, concurrency):
    import httpx

    warmups = max(4, concurrency)
    for i in range(warmups):
        await request_chat(client, cases[i % len(cases)])
    successes, errors = [], Counter()
    waiting = iter(range(requests))

    async def worker():
        for i in waiting:
            try:
                successes.append(await request_chat(client, cases[i % len(cases)]))
            except (TimeoutError, httpx.TimeoutException):
                errors["timeout"] += 1
            except ValueError as exc:
                errors[str(exc)] += 1
            except (httpx.HTTPError, KeyError, TypeError) as exc:
                errors[type(exc).__name__] += 1

    start = perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = perf_counter() - start
    return {"concurrency": concurrency, "warmups": warmups, "requests": requests,
            "successes": len(successes), "errors": dict(errors), "timeouts": errors["timeout"],
            "success_rps": round(len(successes) / elapsed, 2),
            "latency": {key: percentiles(s[key] for s in successes) for key in successes[0]}
            if successes else {}}


async def api_test(workspace, cases, args):
    import httpx
    import uvicorn
    from fastapi import FastAPI
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from app.agent import context, nodes
    from app.agent.graph import agent_graph_lifespan
    from app.api import auth, chat
    from app.config import settings
    from app.core.user_store import init_user_db

    init_user_db()
    app = FastAPI(openapi_url=None)
    app.include_router(auth.router)
    app.include_router(chat.router)
    # 轮流请求四个部门的单轮题，避免会话记忆和预期重试混入吞吐基线。
    workload = sorted((q for q in cases if q["type"] == "lookup"), key=lambda q: q["id"].split("-")[-1])
    with (patch.object(context, "_get_encoder", return_value=None),
          patch.object(nodes, "get_llm", return_value=Replay()), socket.socket() as sock):
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        async with agent_graph_lifespan(workspace / "graph.sqlite") as graph:
            app.state.agent_graph = graph
            server = uvicorn.Server(uvicorn.Config(
                app, host="127.0.0.1", port=port, access_log=False, log_level="error",
                lifespan="off", ws="none", http="h11",
            ))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(10):
                    while not server.started:
                        if task.done():
                            await task
                            raise RuntimeError("回环服务启动失败")
                        await asyncio.sleep(0.01)
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False
                ) as client:
                    login = await client.post("/api/auth/login", data={
                        "username": settings.auth_admin_username,
                        "password": settings.auth_admin_password.get_secret_value(),
                    })
                    token = login.raise_for_status().json()["access_token"]
                    client.headers["Authorization"] = "Bearer " + token
                    empty = {"dept_id": "empty", "question": "如何补办工牌？"}
                    await request_chat(client, empty, mode="empty")
                    # 预设判定 NO、重写为原句。仅验证流程能及时停止，不评价拒答判断能力。
                    negatives = [q for q in cases if not q["answerable"]]
                    for case in negatives:
                        replay = FakeListChatModel(responses=["NO", case["question"]])
                        with patch.object(nodes, "get_llm", return_value=replay):
                            await request_chat(client, case, mode="repeat")
                    contracts = {"login": 1, "empty_dept": 1, "forced_no_repeat": len(negatives)}
                    return contracts, [await load_stage(client, workload, args.requests, c)
                                       for c in args.concurrency]
            finally:
                server.should_exit = True
                await task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true", help="同时运行临时回环 HTTP 服务")
    parser.add_argument("--requests", type=int, default=100, help="每档请求数，不含预热")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    args = parser.parse_args()
    if args.requests < max(args.concurrency) or min(args.concurrency) < 1:
        parser.error("每档并发应在 1 到该档请求总数之间")

    sys.path.insert(0, str(ROOT))
    documents, cases, facts = dataset()
    tracing_off = {k: "false" for k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2",
                                        "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2")}
    # 应用从当前目录加载 .env。所有 app 导入在切换到空白临时目录之后执行。
    with (tempfile.TemporaryDirectory(prefix="rag-bench-") as folder, chdir(folder),
          patch.dict(os.environ, {**tracing_off, "APP_ENV": "test"}),
          offline_index(documents, Path(folder)) as index):
        coverage = index_stats(index, facts)
        report = {"cases": len(cases), "documents": len(documents), "index": coverage,
                  "retrieval": evaluate(index, cases, facts)}
        if args.api:
            report["contracts"], report["api"] = asyncio.run(api_test(Path(folder), cases, args))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        index_error = any(coverage[field]["missing"] or coverage[field]["wrong_page"]
                          for field in ("text", "parent_text"))
        return int(index_error or any(stage["errors"] for stage in report.get("api", [])))


if __name__ == "__main__":
    raise SystemExit(main())
