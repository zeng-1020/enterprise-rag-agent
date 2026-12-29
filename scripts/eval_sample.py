"""用纯虚构的读书节资料验证云端检索、回答与引用。

不读取任何项目 PDF、题库、用户库和生产索引。仅 --live 会调用已配置的模型服务。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from app.agent.graph import build_agent_graph, build_thread_config  # noqa: E402
from app.agent.state import create_initial_state  # noqa: E402
from app.agent.stream import stream_agent_events  # noqa: E402
from app.config import settings  # noqa: E402
from app.core import hybrid  # noqa: E402
from app.core.chunking import PageSpan, process_document  # noqa: E402
from app.core.embedding import CloudEmbeddingService  # noqa: E402
from app.core.retriever import QdrantRetriever  # noqa: E402

# 以下语料、页号和问题都为测试虚构。
DEPT = "virtual_reading_fair"
BOOKLETS = {
    "春日读书节借阅单.pdf": [
        "# 借阅\n普通读者每次可借 3 册，借期为 12 个自然日。",
        "志愿讲读员每次可借 6 册，借期为 20 个自然日。\n# 归还\n图书须在西门蓝色书箱归还。",
    ],
    "春日读书节活动单.pdf": [
        "# 拼图屋\n周日下午的拼图屋须提前 18 小时预约，每场最多 9 人。",
        "# 印章台\n在印章台集齐 5 枚不同图章可兑换 1 张书签。重复图章不计入。",
    ],
}
CASES = [
    ("不同身份", "普通读者和志愿讲读员各能借几本，能借几天？", "3 册 12 个自然日，6 册 20 个自然日"),
    ("跨文档", "图书要还到哪儿，集齐多少枚不同图章可以换书签？", "西门蓝色书箱，5 枚不同图章"),
    ("部分证据", "周日拼图屋需要提前多久预约，取消要收费吗？", "提前 18 小时，未说明取消费用"),
    ("条件", "盖了 5 个章，其中有一枚重复，能兑换书签吗？", "不能，只有 4 枚不同图章"),
    ("无依据", "读书节的自行车租金是多少？", "拒答"),
]


def prepare() -> dict[str, list[dict]]:
    chunks = {}
    for name, pages in BOOKLETS.items():
        spans, offset = [], 0
        for i, page in enumerate(pages, 1):
            spans.append(PageSpan(i, offset, offset + len(page), "text"))
            offset += len(page) + 2
        chunks[name] = process_document("\n\n".join(pages), DEPT, page_spans=spans)
    if sum(len(group) for group in chunks.values()) > 16:
        raise ValueError("虚构语料分块超过 16 条，请检查切块配置")
    return chunks


async def evaluate(chunks: dict[str, list[dict]], cases: list[tuple]) -> list[dict]:
    # 通过本地客户端实际执行过滤、召回及版本切换，不创建远程集合。
    client = QdrantClient(":memory:")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Payload indexes have no effect.*")
            store = QdrantRetriever(
                client=client, embedding_service=CloudEmbeddingService(max_retries=0)
            )
        for name, docs in chunks.items():
            started = time.perf_counter()
            await asyncio.to_thread(store.add_documents, docs, doc_id=name, filename=name)
            print(f"虚构文本入库完成，耗时 {time.perf_counter() - started:.2f}s", flush=True)
        graph = build_agent_graph(InMemorySaver())
        rows = []
        with patch.object(hybrid, "get_retriever", return_value=store):
            for case, question, expected in cases:
                started = time.perf_counter()
                state = create_initial_state(question, DEPT)
                config = build_thread_config(case)
                answer, done = "", {}
                async for event, payload in stream_agent_events(graph, state, config):
                    if event == "status":
                        print(f"{case} {time.perf_counter() - started:.2f}s {payload['message']}", flush=True)
                    if event == "error":
                        raise RuntimeError(payload["message"])
                    if event == "answer":
                        answer += payload["delta"]
                    if event == "done":
                        done = payload
                if not done:
                    raise RuntimeError("本轮未收到完整 done 事件")
                print(case, done["citation_status"], done["timing"], answer, sep="\n", flush=True)
                rows.append({
                    "case": case, "question": question, "answer": answer,
                    "expected": expected, "done": done,
                })
                if done["timed_out"]:
                    print("遇到超时，停止继续请求并保留本轮诊断。", flush=True)
                    break
        return rows
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="用脚本内虚构的读书节资料进行云端测试")
    parser.add_argument("--start", type=int, choices=range(1, len(CASES) + 1), default=1)
    parser.add_argument("--limit", type=int, choices=range(1, len(CASES) + 1), default=len(CASES))
    args = parser.parse_args()
    chunks = prepare()
    if not args.live:
        print(f"已准备 {len(CASES)} 道虚构题。未调用模型，使用 --live 执行真实评测。")
        return
    if not settings.llm_configured or not settings.embedding_configured:
        parser.error("请先配置 LLM 和 Embedding")
    cases = CASES[args.start - 1:args.start - 1 + args.limit]
    rows = asyncio.run(evaluate(chunks, cases))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = ROOT / "data" / "eval_reports" / f"sample-{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "models": {"llm": settings.llm_model, "embedding": settings.embedding_model,
                   "rerank": settings.rerank_model if settings.rerank_api_key else None},
        "deepseek_thinking": settings.deepseek_thinking,
        "evaluate_timeout_seconds": settings.evaluate_timeout_seconds,
        "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
        "synthetic": True, "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {output}。请逐项核对标准答案、原文和引用。")
    if any(row["done"]["timed_out"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
