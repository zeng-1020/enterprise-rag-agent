"""测试生产路由、Dify 条件过滤、真实 PDF 上传接口与故障分支。"""

import json
import tempfile
import threading
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pymupdf
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import SecretStr, ValidationError
from qdrant_client import QdrantClient

from app import main
from app.agent import context, nodes
from app.api import dify, documents
from app.api.auth import CurrentUser, require_admin
from app.config import Settings, settings
from app.core import hybrid
from app.core.chunking import process_document
from app.core.embedding import CloudEmbeddingService, EmbeddingServiceError
from app.core.rerank import RerankClient
from app.core.retriever import QdrantRetriever
from app.main import create_app


class AccessTests(unittest.TestCase):
    def test_prod_hides_debug_pages_and_returns_only_readiness(self):
        with patch.multiple(settings, app_env="prod", debug=False):
            app = create_app()
            app.state.agent_graph = object()
            # 不启动应用 lifespan，避免打开本机工作数据库。
            client = TestClient(app)
            self.addCleanup(client.close)
            for route in ("/docs", "/openapi.json", "/redoc", "/demo"):
                self.assertEqual(client.get(route).status_code, 404, route)
            self.assertEqual(client.get("/health").json(), {"status": "ok", "agent_ready": True})
            app.state.agent_graph = None
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.get("/api/docs").status_code, 401)
            self.assertEqual(client.get("/api/auth/users").status_code, 401)

    def test_prod_rejects_debug_and_normalizes_dify_depts(self):
        with self.assertRaisesRegex(ValidationError, "DEBUG"):
            Settings(_env_file=None, app_env="prod", debug=True)
        config = Settings(_env_file=None, app_env="test", dify_allowed_depts=[" HR ", "中文"])
        self.assertEqual(config.dify_allowed_depts, ["hr", "中文"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            settings, app_env="test", embedding_dim=3, ocr_mode="off",
            dify_api_key=SecretStr("api-test"), dify_allowed_depts=["hr"],
        ))
        backend = QdrantClient(":memory:")
        self.addCleanup(backend.close)
        encoder = Mock()
        encoder.embed_texts.side_effect = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
        encoder.embed_query.return_value = [1.0, 0.0, 0.0]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Payload indexes have no effect.*")
            self.store = QdrantRetriever(client=backend, embedding_service=encoder)
        self.init_store = self.enterContext(patch.object(dify, "get_retriever", return_value=self.store))
        self.enterContext(patch.object(documents, "get_retriever", return_value=self.store))
        self.app = FastAPI()
        self.app.include_router(dify.router)
        self.app.include_router(documents.router)
        self.http = self.enterContext(TestClient(self.app))

    def post(self, conditions=None, dept="HR", key="api-test", top_k=5):
        return self.http.post(
            "/api/dify/retrieval",
            headers={"Authorization": "Bearer " + key} if key else {},
            json={"knowledge_id": dept, "query": "审批", "metadata_condition": conditions,
                  "retrieval_setting": {"top_k": top_k}},
        )

    def test_dify_deny_by_default_and_before_retrieval(self):
        with patch.object(settings, "dify_api_key", None):
            self.assertEqual(self.post().status_code, 401)
        self.assertEqual(self.post(key=None).status_code, 401)
        self.assertEqual(self.post(key="invalid").status_code, 401)
        self.assertEqual(self.post(dept="ops").status_code, 403)
        with patch.multiple(settings, app_env="prod", dify_allowed_depts=[]):
            self.assertEqual(self.post().status_code, 403)
        self.init_store.assert_not_called()

    def test_conditions_cannot_change_tenant_or_be_silently_ignored(self):
        for field, op, value in (("dept_id", "is", "ops"), ("is_active", "is", "False"),
                                 ("filename", "contains", "a"), ("doc_id", "in", "id"),
                                 ("doc_id", "is", ["id"])):
            with self.subTest(field=field, op=op):
                condition = {"name": field, "comparison_operator": op, "value": value}
                self.assertEqual(self.post({"conditions": [condition]}).status_code, 422)
        self.init_store.assert_not_called()

    def test_qdrant_filters_before_limit_and_keeps_tenant_and_version(self):
        for dept, doc_id, text in (("hr", "first", "旧版"), ("hr", "first", "当前"),
                                    ("hr", "second", "其他"), ("ops", "first", "另一个部门")):
            self.store.add_documents(process_document(text, dept), doc_id=doc_id, filename=doc_id + ".pdf")
        a = {"name": "doc_id", "comparison_operator": "is", "value": "first"}
        b = {"name": "filename", "comparison_operator": "in", "value": ["second.pdf"]}
        self.assertEqual(self.post({"conditions": [a, b]}).json()["records"], [])
        rows = self.post({"logical_operator": "or", "conditions": [a, b]}).json()["records"]
        self.assertCountEqual([r["content"] for r in rows], ["当前", "其他"])
        for clause, expected in ((a, "当前"), (b, "其他")):
            records = self.post({"conditions": [clause]}, top_k=1).json()["records"]
            self.assertEqual([row["content"] for row in records], [expected])

    def test_full_lifespan_pdf_to_cited_answer_and_delete(self):
        """运行应用的实际 lifespan 和全部路由，隔离三个存储与模型服务。"""
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(
            settings, auth_db_path=str(temp / "users.sqlite"),
            auth_admin_username="doc_admin", auth_admin_password=SecretStr("test-admin-login"),
            auth_hr_username="doc_reader", auth_hr_password=SecretStr("test-staff-login"),
            auth_hr_dept_id="hr", jwt_secret_key=SecretStr("unit-test-only-" * 3),
        ))
        self.enterContext(patch.object(documents, "TMP_DIR", temp))
        self.enterContext(patch.object(main, "DEFAULT_CHECKPOINT_DB_PATH", temp / "chat.sqlite"))
        self.enterContext(patch.object(context, "_get_encoder", return_value=None))
        self.enterContext(patch.object(hybrid, "get_retriever", return_value=self.store))
        self.enterContext(patch.object(hybrid, "get_rerank_client", return_value=Mock(enabled=False)))
        quote = "Return the books within 12 days."
        answer = f"借期为 12 天 [1]。\n\n依据：\n[1] {quote}"
        model = FakeListChatModel(responses=["YES", answer])
        self.enterContext(patch.object(nodes, "get_llm", return_value=model))
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page().insert_text((60, 90), quote)
            data = pdf.tobytes()

        app = create_app()
        with TestClient(app) as client:
            def login(username, password):
                response = client.post("/api/auth/login", data={"username": username, "password": password})
                self.assertEqual(response.status_code, 200)
                return {"Authorization": "Bearer " + response.json()["access_token"]}

            def ask():
                response = client.post("/api/chat", headers=staff, json={
                    "thread_id": "reading", "question": "What is the return period for books?",
                })
                self.assertEqual(response.status_code, 200)
                events = [json.loads(line[6:]) for line in response.text.splitlines()
                          if line.startswith("data: ")]
                return "".join(event.get("delta", "") for event in events), events[-1]

            self.assertTrue(client.get("/health").json()["agent_ready"])
            self.assertIn("loginForm", client.get("/").text)
            admin = login("doc_admin", "test-admin-login")
            staff = login("doc_reader", "test-staff-login")
            upload = client.post("/api/docs/upload", headers=admin, data={"dept_id": "hr"},
                                 files={"file": ("books.pdf", data, "application/pdf")})
            self.assertEqual(upload.status_code, 200, upload.text)
            self.assertEqual(upload.json()["status"], "created")
            text, done = ask()
            self.assertEqual(text, answer)
            self.assertEqual(done["citation_status"], "mapped")
            source, = done["citations"]
            self.assertTrue(source["quote_matched"])
            self.assertEqual((source["filename"], source["page_start"], source["excerpt"]),
                             ("books.pdf", 2, quote))
            deleted = client.delete("/api/docs/books.pdf?dept_id=hr", headers=admin)
            self.assertEqual(deleted.status_code, 200, deleted.text)
            refusal, empty = ask()
            self.assertEqual(refusal, nodes.NO_EVIDENCE_REFUSAL)
            self.assertEqual(empty["citations"], [])
            self.assertEqual(empty["retry_count"], 0)
        self.assertIsNone(app.state.agent_graph)

    def test_pdf_to_dify_preserves_pages_and_idempotency(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(documents, "TMP_DIR", Path(temp)))
        self.app.dependency_overrides[require_admin] = lambda: CurrentUser(username="test", role="admin")
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((60, 90), "A sample manual about policies and approvals.")
            data = pdf.tobytes()
        results = []
        for _ in range(2):
            response = self.http.post("/api/docs/upload", data={"dept_id": "HR"},
                                      files={"file": ("sample.pdf", data, "application/pdf")})
            self.assertEqual(response.status_code, 200, response.text)
            results.append(response.json())
            self.assertEqual(list(Path(temp).glob("*.pdf")), [])
        self.assertEqual([r["status"] for r in results], ["created", "unchanged"])
        self.assertEqual(results[0]["ingest_hash"], results[1]["ingest_hash"])
        self.assertNotEqual(results[0]["doc_hash"], results[0]["ingest_hash"])
        records = self.post().json()["records"]
        self.assertEqual(records[0]["metadata"]["page_start"], 1)
        self.assertEqual(records[0]["metadata"]["page_end"], 1)


class ResilienceTests(unittest.TestCase):
    def test_reranker_reuses_http_client_and_releases_it(self):
        requests = []

        def handle(request):
            requests.append(request)
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.8}]})

        client_cls = httpx.Client
        transport = httpx.MockTransport(handle)
        reranker = RerankClient(api_key="local-fixture", base_url="https://mock.test", model="local")
        self.addCleanup(reranker.close)
        with patch("app.core.rerank.httpx.Client", side_effect=lambda: client_cls(
            transport=transport, trust_env=False
        )) as create:
            for _ in range(2):
                self.assertEqual(reranker.rerank("问题", ["证据"], 1), [(0, 0.8)])
            self.assertEqual(len(requests), 2)
            create.assert_called_once()
            first = reranker._transport()
            reranker.close()
            self.assertTrue(first.is_closed)
            self.assertEqual(reranker.rerank("问题", ["证据"], 1), [(0, 0.8)])
            self.assertEqual(create.call_count, 2)

    def test_embedding_request_uses_query_timeout_and_no_nested_retries(self):
        service = CloudEmbeddingService(max_retries=3, retry_backoff=0)
        with patch.multiple(settings, embedding_timeout=60, embedding_query_timeout=7,
                            embedding_api_key=SecretStr("fixture")), \
                patch("app.core.embedding.OpenAIEmbeddings") as constructor:
            client = constructor.return_value
            client.embed_query.side_effect = TimeoutError("do not echo")
            with self.assertRaisesRegex(EmbeddingServiceError, "尝试 1 次") as caught:
                service.embed_query("test")
            self.assertNotIn("do not echo", str(caught.exception))
            self.assertEqual(client.embed_query.call_count, 1)
            self.assertEqual(constructor.call_args.kwargs["request_timeout"], 7)
            self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
            client.embed_documents.side_effect = [TimeoutError(), [[0.1] * settings.embedding_dim]]
            self.assertEqual(len(service.embed_texts(["hello"])), 1)
            self.assertEqual(client.embed_documents.call_count, 2)
            self.assertEqual(constructor.call_args.kwargs["request_timeout"], 60)
            bad = RuntimeError("invalid request")
            bad.status_code = 400
            client.embed_documents.side_effect = bad
            with self.assertRaisesRegex(EmbeddingServiceError, "HTTP 400"):
                service.embed_texts(["hello"])
            self.assertEqual(client.embed_documents.call_count, 3)

    def test_parallel_routes_and_explicit_degradation(self):
        barrier = threading.Barrier(2, timeout=3)
        retriever = Mock()
        chunk = {"dept_id": "hr", "doc_id": "d", "text": "匹配", "parent_id": "p"}

        def branch(**kwargs):
            barrier.wait()
            return [chunk]

        retriever.search.side_effect = retriever.bm25_search.side_effect = branch
        with patch.object(hybrid, "get_retriever", return_value=retriever), \
                patch.object(hybrid, "get_rerank_client", return_value=Mock(enabled=False)):
            stats = {}
            rows = hybrid.hybrid_search("查询", "hr", stats=stats)
            self.assertEqual(len(rows), 1)
            self.assertEqual(stats["failed_routes"], [])
            self.assertEqual(stats["rerank"], "disabled")
            self.assertEqual(stats["vector_hits"], 1)
            self.assertEqual(stats["bm25_hits"], 1)
            retriever.search.side_effect = TimeoutError()
            retriever.bm25_search.side_effect = None
            retriever.bm25_search.return_value = [chunk]
            with self.assertLogs("app.core.hybrid", "ERROR"):
                self.assertEqual(len(hybrid.hybrid_search("查询", "hr", stats=stats)), 1)
                self.assertEqual(stats["failed_routes"], ["vector"])
                retriever.bm25_search.return_value = []
                with self.assertRaises(hybrid.RetrievalUnavailable):
                    hybrid.hybrid_search("查询", "hr")
                retriever.bm25_search.side_effect = TimeoutError()
                with self.assertRaises(hybrid.RetrievalUnavailable):
                    hybrid.hybrid_search("查询", "hr")
