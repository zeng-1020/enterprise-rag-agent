"""Dify 外部知识库接口冒烟：验证 /api/dify/retrieval 的响应契约。

检查项：
- HTTP 200，返回 ``{"records": [...]}``；
- 每条记录 content 非空、title 非空、metadata 为对象（不能为 null）；
- score 位于 [0, 1]，且不低于请求的 score_threshold；
- 记录数不超过 top_k。

前提：服务已启动，知识库中已有可命中的文档。
用法：
    .\\.venv\\Scripts\\python.exe scripts\\dify_smoke.py
    .\\.venv\\Scripts\\python.exe scripts\\dify_smoke.py --knowledge-id hr_dept --query "出差住宿标准是多少？"
    # 在进程环境设置 DIFY_API_KEY 或显式提供 --api-key
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def main() -> int:
    _configure_stdout()

    parser = argparse.ArgumentParser(description="POST /api/dify/retrieval 冒烟测试")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--knowledge-id", default="hr_dept")
    parser.add_argument("--query", default="出差住宿标准是多少？")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--api-key", default=os.environ.get("DIFY_API_KEY", ""), help="Dify 服务密钥")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    if not args.api_key:
        parser.error("请先设置环境变量 DIFY_API_KEY 或提供 --api-key")

    base = args.base_url.rstrip("/")
    url = f"{base}/api/dify/retrieval"

    headers = {"Accept": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    payload = {
        "knowledge_id": args.knowledge_id,
        "query": args.query,
        "retrieval_setting": {
            "top_k": args.top_k,
            "score_threshold": args.score_threshold,
        },
    }

    print(f"[request] POST {url}")
    print(f"[request] {json.dumps(payload, ensure_ascii=False)}")

    # Windows 的系统代理（注册表）会被 httpx 读取，但不会应用其中的
    # ProxyOverride 例外列表，导致访问 127.0.0.1 也被转发到代理并收到 502；
    # 本地冒烟显式关闭环境代理。
    with httpx.Client(trust_env=False, timeout=args.timeout) as client:
        resp = client.post(url, json=payload, headers=headers)
    print(f"[response] HTTP {resp.status_code}")

    if resp.status_code != 200:
        print(resp.text[:500])
        return 1

    body = resp.json()
    records = body.get("records")

    checks = {
        "records 是列表": isinstance(records, list),
        "记录数不超过 top_k": isinstance(records, list)
        and len(records) <= args.top_k,
        "所有 content 非空": isinstance(records, list)
        and all(isinstance(r.get("content"), str) and r["content"] for r in records),
        "所有 title 非空": isinstance(records, list)
        and all(isinstance(r.get("title"), str) and r["title"] for r in records),
        "所有 metadata 为对象": isinstance(records, list)
        and all(isinstance(r.get("metadata"), dict) for r in records),
        "所有 score 在 [0,1]": isinstance(records, list)
        and all(0.0 <= float(r.get("score", -1)) <= 1.0 for r in records),
        "所有 score 不低于阈值": isinstance(records, list)
        and all(
            float(r.get("score", -1)) >= args.score_threshold for r in records
        ),
    }

    if isinstance(records, list):
        for index, record in enumerate(records, start=1):
            preview = record["content"].replace("\n", " ")[:40]
            print(
                f"#{index} score={record['score']:.4f} "
                f"title={record['title']!r} content={preview!r}"
            )

    print("-" * 72)
    failed = [name for name, ok in checks.items() if not ok]
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("-" * 72)

    if failed:
        print(f"[FAIL] {len(failed)} 项未通过")
        return 1
    print(f"[PASS] Dify 外部知识库契约检查通过（{len(records)} 条记录）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
