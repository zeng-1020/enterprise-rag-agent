"""按真实 LangGraph 和 FastAPI SSE 协议验证会话与证据。模型、检索都不联网。"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from app.agent import nodes
from app.agent.citations import align_sources, check_citations
from app.agent.graph import build_agent_graph, build_thread_config
from app.agent.state import create_initial_state
from app.agent.stream import TIMEOUT_DEGRADED_PREFIX, TIMEOUT_FALLBACK_MESSAGE, stream_agent_events
from app.api import auth, chat
from app.config import settings
from app.core import user_store
from app.core.hybrid import RetrievalUnavailable


def sample(dept="hr", title="报销指南.pdf"):
    return {
        "dept_id": dept, "doc_id": "d", "filename": title, "parent_id": "p",
        "parent_text": "报销由财务部审核。\n须在 17 天内提交。", "text": "报销由财务部审核。",
        "page_start": 1, "page_end": 1, "parent_page_start": 1, "parent_page_end": 2,
    }


class Model:
    def __init__(self):
        self.prompts = []

    async def ainvoke(self, messages):
        prompt = messages[0].content
        if "补全助手" in prompt:
            return AIMessage(content="报销期限")
        return AIMessage(content="YES")

    async def astream(self, messages):
        self.prompts.append(messages[-1].content)
        yield AIMessage(content="须在 17 天内提交。[1]\n\n依据：\n[1] 须在 17 天内提交。")


def parse_sse(response):
    assert response.status_code == 200, response.status_code
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for line in response.text.splitlines():
        if line.startswith("event: "):
            event = line[7:]
        if line.startswith("data: "):
            events.append((event, json.loads(line[6:])))
    return events


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.enterClassContext(patch.multiple(
            settings, app_env="test", auth_db_path=str(Path(temp) / "users.sqlite"),
            jwt_secret_key=SecretStr("test-scope-" * 5),
            auth_admin_username="test_admin", auth_admin_password=SecretStr("admin-for-test"),
            auth_hr_username="sample_hr", auth_hr_password=SecretStr("employee-test"),
            auth_hr_dept_id="hr",
        ))
        cls.enterClassContext(patch.object(user_store, "_PBKDF2_ITERATIONS", 1000))
        user_store.create_employee("employee_b", "second-employee", "hr")
        app = FastAPI()
        app.include_router(auth.router)
        app.include_router(chat.router)
        cls.app = app
        cls.client = cls.enterClassContext(TestClient(app))
        cls.hr = cls.login("sample_hr", "employee-test")
        cls.other = cls.login("employee_b", "second-employee")
        cls.admin = cls.login("test_admin", "admin-for-test")

    @classmethod
    def login(cls, username, password):
        response = cls.client.post("/api/auth/login", data={"username": username, "password": password})
        assert response.status_code == 200
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    def setUp(self):
        self.app.state.agent_graph = build_agent_graph(InMemorySaver())
        self.model = Model()
        self.enterContext(patch.object(nodes, "get_llm", return_value=self.model))
        self.search = self.enterContext(patch.object(
            nodes, "hybrid_search", side_effect=lambda **kw: [sample(kw["dept_id"])]
        ))

    def ask(self, headers, q, dept=None):
        data = {"thread_id": "public-01", "question": q, "dept_id": dept}
        events = parse_sse(self.client.post("/api/chat", headers=headers, json=data))
        self.assertEqual(events[-1][0], "done", events)
        self.assertEqual(events[-1][1]["thread_id"], data["thread_id"])
        return events[-1][1]

    def test_account_and_department_scope_with_same_public_id(self):
        self.assertEqual(self.ask(self.hr, "第一组记号", "finance")["dept_id"], "hr")
        self.ask(self.other, "同部门另一人")
        self.assertNotIn("第一组记号", self.model.prompts[-1])
        self.ask(self.hr, "继续了解办理条件")
        self.assertIn("第一组记号", self.model.prompts[-1])
        self.assertNotIn("同部门另一人", self.model.prompts[-1])
        self.ask(self.admin, "管理员内部事项", "HR")
        self.assertNotIn("第一组记号", self.model.prompts[-1])
        self.ask(self.admin, "另一个部门", "ops")
        self.assertNotIn("管理员内部事项", self.model.prompts[-1])
        self.ask(self.admin, "继续处理", "hr")
        self.assertIn("管理员内部事项", self.model.prompts[-1])
        self.assertNotIn("另一个部门", self.model.prompts[-1])

    def test_recreated_account_does_not_inherit_token_or_history(self):
        user_store.create_employee("temporary", "old-account", "hr")
        token = self.login("temporary", "old-account")
        self.ask(token, "旧账号的提问")
        user_store.delete_employee("temporary")
        user_store.create_employee("temporary", "new-account", "hr")
        self.assertEqual(self.client.get("/api/auth/me", headers=token).status_code, 401)
        new_token = self.login("temporary", "new-account")
        profile = self.client.get("/api/auth/me", headers=new_token).json()
        self.assertEqual(set(profile), {"username", "role", "dept_id"})
        self.ask(new_token, "新账号的提问")
        self.assertNotIn("旧账号的提问", self.model.prompts[-1])

    def test_character_limit_scoped_and_public_id_stable(self):
        with patch.object(settings, "conversation_max_chars", 100):
            self.ask(self.hr, "文" * 90)
            done = self.ask(self.hr, "继续")
            self.assertTrue(done["window_limit_exceeded"])
            self.assertEqual(done["citations"], [])
            self.assertNotIn("window_limit_exceeded", self.ask(self.other, "继续"))

    def test_current_turn_citations_and_timings(self):
        graph = self.app.state.agent_graph
        with patch.object(graph, "aget_state", wraps=graph.aget_state) as read_state:
            done = self.ask(self.hr, "我应何时提交？")
            # 只有提交前检查会话长度需要额外读状态，结束时直接复用根图结果。
            self.assertEqual(read_state.await_count, 1)
        self.assertEqual(done["citation_status"], "mapped")
        self.assertEqual(done["invalid_citations"], [])
        self.assertEqual(done["citations"][0]["filename"], "报销指南.pdf")
        self.assertEqual(done["citations"][0]["page_end"], 2)
        self.assertEqual(done["citations"][0]["excerpt"], "须在 17 天内提交。")
        self.assertTrue(done["citations"][0]["quote_matched"])
        self.assertIn("来源文件《报销指南.pdf》", self.model.prompts[-1])
        self.assertGreaterEqual(done["timing"]["total_ms"], done["timing"]["first_answer_ms"])
        self.assertIn("generate", done["timing"]["nodes_ms"])
        self.search.side_effect = lambda **kw: kw["stats"].update(fused_hits=0) or []
        empty = self.ask(self.hr, "库里有什么？")
        self.assertEqual(empty["is_relevant"], "NO")
        self.assertEqual(empty["citations"], [])
        self.assertEqual(empty["retry_count"], 0)
        self.assertEqual(self.search.call_count, 2)

    def test_retrieval_error_has_no_false_refusal_or_done(self):
        self.search.side_effect = RetrievalUnavailable("内部详情")
        response = self.client.post("/api/chat", headers=self.hr, json={
            "thread_id": "error", "question": "测试",
        })
        events = parse_sse(response)
        self.assertEqual(events[-1][0], "error")
        self.assertEqual(events[-1][1]["code"], "retrieval_unavailable")
        self.assertNotIn("内部详情", response.text)
        self.assertFalse(any(event in {"done", "answer"} for event, payload in events))

    def test_repeated_rewrite_stops_before_second_retrieval(self):
        async def no_evidence(messages):
            if "改写助手" in messages[0].content:
                return AIMessage(content="编号 Ａ１２３？")
            return AIMessage(content="NO")

        self.model.ainvoke = no_evidence
        done = self.ask(self.hr, "编号 A123")
        self.assertTrue(done["repeated_query"])
        self.assertEqual(done["retry_count"], 1)
        self.assertEqual(self.search.call_count, 1)

    def test_evaluation_timeout_preserves_unverified_material_and_stage(self):
        async def stuck(_):
            await asyncio.sleep(3)

        self.model.ainvoke = stuck
        with patch.object(settings, "evaluate_timeout_seconds", 0.05):
            events = parse_sse(self.client.post("/api/chat", headers=self.hr, json={
                "thread_id": "stuck", "question": "何时交报销单？",
            }))
        text = "".join(data["delta"] for name, data in events if name == "answer")
        self.assertTrue(text.startswith(TIMEOUT_DEGRADED_PREFIX))
        self.assertIn("报销指南.pdf · 第 1–2 页", text)
        self.assertIn("须在 17 天内提交。", text)
        done = events[-1][1]
        self.assertTrue(done["timed_out"])
        self.assertEqual(done["timing"]["interrupted_node"], "evaluate")
        self.assertLess(done["timing"]["total_ms"], 2000)
        self.assertIn("evaluate", done["timing"]["nodes_ms"])
        self.assertEqual(done["citations"], [])
        self.assertEqual(self.search.call_count, 1)

    def test_timeout_in_rewrite_never_displays_rejected_snippets(self):
        async def fail_rewrite(messages):
            if "改写助手" in messages[0].content:
                raise TimeoutError
            return AIMessage(content="NO")

        self.model.ainvoke = fail_rewrite
        events = parse_sse(self.client.post("/api/chat", headers=self.hr, json={
            "thread_id": "no", "question": "租车费用是多少？",
        }))
        self.assertEqual(events[-2], ("answer", {"delta": TIMEOUT_FALLBACK_MESSAGE}))
        self.assertEqual(events[-1][1]["timing"]["interrupted_node"], "rewrite")
        self.assertTrue(events[-1][1]["timed_out"])


class QueryTests(unittest.TestCase):
    def test_followup_candidates_and_standalone_controls(self):
        path = Path(__file__).parent / "fixtures" / "rag_cases.jsonl"
        items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in items:
            if row["type"] == "followup":
                with self.subTest(row["id"]):
                    self.assertTrue(nodes._needs_condensation(row["question"]))
        for question in ("员工培训的费用报销流程是什么？", "如何申请发票？", "归还备用金的期限"):
            self.assertFalse(nodes._needs_condensation(question))

    def test_only_explicit_single_verdict_can_trigger_generation(self):
        for verdict in (" YES ", "**yes**。", "ＹＥＳ"):
            self.assertEqual(nodes._parse_yes_no(verdict), "YES")
        for verdict in ("YES/NO", "yesterday", "NO", "not YES", "无法判定", ""):
            self.assertEqual(nodes._parse_yes_no(verdict), "NO")


class CitationTests(unittest.TestCase):
    def test_one_number_can_support_multiple_verified_quotes(self):
        doc = sample()
        body = "报销部门[1]，报销期限[1]。\n\n依据：\n"
        lines = "[1] 报销由财务部审核。\n[1] 须在 17 天内提交。"
        report = check_citations(body + lines, [doc["parent_text"]], [doc])
        self.assertEqual(report["citation_status"], "mapped")
        item, = report["citations"]
        self.assertEqual(item["excerpts"], doc["parent_text"].splitlines())
        self.assertTrue(item["quote_matched"])
        self.assertEqual(item["page_end"], 2)
        # 不能使用最后一段正确的摘录掩盖前一段伪引文。
        mixed = check_citations(body + "[1] 截止 20 天。\n" + lines, [doc["parent_text"]], [doc])
        self.assertFalse(mixed["citations"][0]["quote_matched"])
        self.assertNotIn("20 天", mixed["citations"][0]["excerpt"])

    def test_appendix_alone_does_not_certify_the_body(self):
        doc = sample()
        result = check_citations("结论。\n依据：\n[1] 报销由财务部审核。", [doc["parent_text"]], [doc])
        self.assertEqual(result["citation_status"], "missing")
        self.assertEqual(result["citations"], [])

    def test_duplicate_and_missing_sources(self):
        doc = sample()
        contexts = [doc["parent_text"], "无来源"]
        sources = align_sources(contexts, [sample("other"), doc, sample(title="另一份")], "hr")
        result = check_citations("内容[1][1][2][7]。\n依据：\n[1] 不存在的引文", contexts, sources)
        self.assertEqual(result["invalid_citations"], [2, 7])
        self.assertEqual(result["citation_status"], "invalid")
        self.assertEqual(len(result["citations"]), 1)
        item = result["citations"][0]
        self.assertEqual(item["filename"], doc["filename"])
        self.assertEqual(item["excerpt"], doc["text"])
        self.assertFalse(item["quote_matched"])
        self.assertEqual(item["page_end"], 1)
        self.assertEqual(check_citations("无引用", contexts, sources)["citation_status"], "missing")
        self.assertEqual(check_citations(nodes.NO_EVIDENCE_REFUSAL, [], [])["citation_status"], "none")

    def test_never_invents_legacy_page(self):
        doc = {"doc_id": "file", "text": "原文", "parent_text": "原文"}
        result = check_citations("结论。[1]\n依据：\n[1] 原文", ["原文"], [doc])
        self.assertNotIn("page_start", result["citations"][0])


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_final_output_rejects_other_turn(self):
        class IncompleteGraph:
            async def astream_events(self, *args, **kwargs):
                yield {"event": "on_chain_end", "parent_ids": [], "data": {"output": {}}}

            async def aget_state(self, config):
                return SimpleNamespace(values={
                    "turn_id": "other", "dept_id": "hr",
                    "messages": [AIMessage(content="上轮的拒答")], "is_relevant": "NO",
                })

        with self.assertLogs("app.agent.stream", "ERROR"):
            events = [event async for event in stream_agent_events(
                IncompleteGraph(), create_initial_state("测试", "hr"), build_thread_config("id")
            )]
        self.assertEqual([event for event, _ in events], ["status", "error"])

    async def test_old_snapshot_cannot_become_timeout_response(self):
        class StalledGraph:
            async def astream_events(self, *args, **kwargs):
                await asyncio.sleep(10)
                yield {}

            async def aget_state(self, config):
                return SimpleNamespace(values={"turn_id": "other", "parent_contexts": ["过期片段"]})

        events = [event async for event in stream_agent_events(
            StalledGraph(), create_initial_state("测试", "hr"), build_thread_config("id"),
            timeout_seconds=0.02,
        )]
        self.assertEqual(events[-2][1]["delta"], TIMEOUT_FALLBACK_MESSAGE)
        self.assertEqual(events[-1][1]["citations"], [])

    async def test_duplicate_inflight_turn_released_on_disconnect(self):
        graph = build_agent_graph(InMemorySaver())
        args = graph, create_initial_state("问题", "hr"), build_thread_config("test-turn"), "public"
        first = chat._stream_chat(*args)
        self.assertEqual((await anext(first))["event"], "status")
        duplicate = [event async for event in chat._stream_chat(*args)]
        self.assertEqual([event["event"] for event in duplicate], ["error"])
        await first.aclose()
        self.assertNotIn("test-turn", chat._active_turns)
