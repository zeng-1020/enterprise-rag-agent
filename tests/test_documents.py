"""隔离的文档生命周期测试。内存 Qdrant，合成 PDF，无外部模型调用。"""

import tempfile
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
from qdrant_client import QdrantClient
from qdrant_client.models import UpdateStatus

from app.api.documents import _compute_ingest_hash
from app.config import Settings, settings
from app.core import hybrid
from app.core.chunking import PageSpan, process_document
from app.core.ocr import OcrConfig, OcrReport, extract_markdown
from app.core.retriever import DocumentConflictError, QdrantRetriever


class ChunkTests(unittest.TestCase):
    def test_page_offsets_preserve_headings_and_omit_blank_pages(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "sample.pdf"
            with pymupdf.open() as source:
                for content in ("First page has a leave policy of 17 days.", "",
                                "Third page specifies the approval process."):
                    page = source.new_page()
                    if content:
                        page.insert_text((65, 122), content)
                source.save(pdf)
            markdown, report = extract_markdown(pdf, OcrConfig(mode="off"))
        self.assertEqual([p.page for p in report.page_spans], [1, 3])
        self.assertEqual(report.pages_blank, [2])
        self.assertNotIn("page_spans", report.as_dict())
        for span, expected in zip(report.page_spans, ("First", "Third"), strict=True):
            self.assertIn(expected, markdown[span.start:span.end])
        chunks = process_document(markdown, "HR", page_spans=report.page_spans)
        self.assertEqual(chunks[0]["page_start"], 1)
        self.assertEqual(chunks[-1]["page_end"], 3)
        self.assertEqual(chunks[0]["dept_id"], "hr")

    def test_duplicate_headings_and_page_boundaries(self):
        page = "# 标题\n相同正文"
        spans = [PageSpan(1, 0, len(page), "text"),
                 PageSpan(4, len(page) + 2, len(page) * 2 + 2, "ocr")]
        chunks = process_document(page + "\n\n" + page, "A", page_spans=spans)
        self.assertEqual([(c["page_start"], c["chunk_type"]) for c in chunks], [(1, "text"), (4, "ocr")])
        self.assertNotEqual(chunks[0]["parent_id"], chunks[1]["parent_id"])
        self.assertNotIn("page_start", process_document("没有 PDF 页码", "a")[0])

    def test_splitter_and_hash_follow_config_even_with_same_chunk_count(self):
        report = OcrReport(False, None, None, 2)
        text = "abcd\n\nefgh"
        spans = [PageSpan(1, 0, 4, "text"), PageSpan(2, 6, 10, "text")]
        with patch.object(settings, "chunk_size", 6), patch.object(settings, "chunk_overlap", 2):
            chunks = process_document(text, "a", page_spans=spans)
            first = _compute_ingest_hash("raw", text, report)
            self.assertEqual([c["text"] for c in chunks], ["abcd\n\n", "\n\nefgh"])
            self.assertEqual([c["page_start"] for c in chunks], [1, 2])
            self.assertEqual([c["parent_page_end"] for c in chunks], [2, 2])
            with patch.object(settings, "chunk_overlap", 1):
                self.assertEqual(len(process_document(text, "a")), 2)
                self.assertNotEqual(first, _compute_ingest_hash("raw", text, report))
            self.assertEqual(first, _compute_ingest_hash("raw", text, report))
            report.page_spans = spans
            self.assertNotEqual(first, _compute_ingest_hash("raw", text, report))
        with self.assertRaises(ValueError):
            Settings(_env_file=None, chunk_size=5, chunk_overlap=5)


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(settings, "embedding_dim", 3))
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.encoder = Mock()
        self.encoder.embed_texts.side_effect = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
        self.encoder.embed_query.return_value = [1.0, 0.0, 0.0]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Payload indexes have no effect.*")
            self.store = QdrantRetriever(
                collection_name="test_chunks", client=self.client, embedding_service=self.encoder
            )

    def write(self, value, dept="hr", doc_id="manual"):
        return self.store.add_documents(
            process_document(value, dept), doc_id=doc_id, filename=doc_id + ".pdf"
        )

    def active(self, dept="hr"):
        return {c["text"] for c in self.store.search("policy", dept)}

    def test_publish_between_recalls_never_ranks_two_versions(self):
        self.write("旧版条款")
        ready = threading.Event()
        keyword = self.store.bm25_search
        vector = self.store.search

        def keyword_first(**kwargs):
            result = keyword(**kwargs)
            ready.set()
            return result

        def vector_after_publish(**kwargs):
            self.assertTrue(ready.wait(timeout=2))
            self.write("新版条款")
            return vector(**kwargs)

        stats = {}
        with patch.object(self.store, "bm25_search", side_effect=keyword_first), \
                patch.object(self.store, "search", side_effect=vector_after_publish), \
                patch.object(hybrid, "get_retriever", return_value=self.store), \
                patch.object(hybrid, "get_rerank_client", return_value=Mock(enabled=False)):
            rows = hybrid.hybrid_search("条款", "HR", stats=stats)
        self.assertEqual([r["text"] for r in rows], ["新版条款"])
        self.assertEqual(stats["refresh_count"], 1)
        self.assertEqual(stats["fused_hits"], 1)
        self.assertEqual(stats["failed_routes"], [])

    def test_persistent_changes_stop_before_reranking(self):
        self.write("条款")
        with patch.object(self.store, "view_revision", side_effect=[0, 1, 1, 2]), \
                patch.object(hybrid, "get_retriever", return_value=self.store), \
                patch.object(hybrid, "get_rerank_client") as reranker:
            with self.assertRaises(hybrid.RetrievalUnavailable):
                hybrid.hybrid_search("条款", "hr")
        reranker.assert_not_called()

    def test_idempotent_and_scoped_cache_invalidation(self):
        self.write("旧条款")
        self.write("法务条款", "legal")
        other = self.store._get_bm25_index("legal")
        self.assertTrue(self.store.bm25_search("旧条款", "hr"))
        self.assertEqual(self.write("旧条款").status, "unchanged")
        self.assertEqual(self.encoder.embed_texts.call_count, 2)
        self.assertEqual(self.write("新条款").deactivated_points, 1)
        self.assertIs(other, self.store._get_bm25_index("legal"))
        self.assertEqual(self.active(), {"新条款"})
        self.assertEqual(self.store.bm25_search("新条款", "hr")[0]["text"], "新条款")
        self.assertEqual(self.store.search("旧", "hr", is_active=False)[0]["text"], "旧条款")
        with self.assertRaises(DocumentConflictError):
            self.store.move_document_department(doc_id="manual", dept_id="hr", new_dept_id="legal")
        self.store.move_document_department(doc_id="manual", dept_id="hr", new_dept_id="ops")
        self.assertFalse(self.active())
        self.assertFalse(self.store.bm25_search("新条款", "hr"))
        self.assertEqual(self.active("ops"), {"新条款"})
        self.assertEqual(self.store.delete_document(doc_id="manual", dept_id="ops"), 1)
        self.assertFalse(self.active("ops"))
        self.assertEqual(self.active("legal"), {"法务条款"})

    def test_batch_failure_after_write_keeps_old_version_and_removes_partial_points(self):
        self.write("# 公共\n共同段落\n# 旧\n旧内容")
        original = self.active()
        upload = self.client.upsert
        self.enterContext(patch("app.core.retriever.UPSERT_BATCH_SIZE", 1))
        calls = []

        def interrupted(**kwargs):
            result = upload(**kwargs)
            calls.append(1)
            self.assertEqual(self.active(), original)
            if len(calls) == 2:
                raise TimeoutError("写入后断开")
            return result

        with patch.object(self.client, "upsert", side_effect=interrupted):
            with self.assertRaises(TimeoutError):
                self.write("# 公共\n共同段落\n# 新\n新内容\n# 三\n更多")
        self.assertEqual(self.active(), original)
        self.assertEqual(self.client.count("test_chunks").count, 2)

    def test_delayed_status_cannot_publish(self):
        self.write("上一版")
        with patch.object(self.client, "upsert", return_value=Mock(status=UpdateStatus.ACKNOWLEDGED)):
            with self.assertRaises(RuntimeError):
                self.write("下一版")
        self.assertEqual(self.active(), {"上一版"})

    def test_switch_failure_after_deactivation_restores_source_and_drops_target(self):
        self.write("旧版")
        change = self.client.set_payload

        def interrupted(**kwargs):
            result = change(**kwargs)
            if not kwargs["payload"]["is_active"]:
                raise TimeoutError("旧版停用后断开")
            return result

        with patch.object(self.client, "set_payload", side_effect=interrupted):
            with self.assertRaises(TimeoutError):
                self.write("新版")
            with self.assertRaises(TimeoutError):
                self.store.move_document_department(doc_id="manual", dept_id="hr", new_dept_id="ops")
        self.assertEqual(self.active(), {"旧版"})
        self.assertFalse(self.active("ops"))
        self.assertEqual(self.client.count("test_chunks").count, 1)

    def test_simultaneous_uploads_of_same_document(self):
        start = threading.Barrier(6)

        def upload(index):
            start.wait(timeout=5)
            return self.write("相同内容", "Hr" if index % 2 else "HR").status

        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(upload, range(6)))
        self.assertCountEqual(statuses, ["created"] + ["unchanged"] * 5)
        self.assertEqual(self.encoder.embed_texts.call_count, 1)
        self.assertEqual(self.active(), {"相同内容"})

    def test_simultaneous_edits_never_leave_two_active_versions(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = [r.status for r in pool.map(self.write, ["版本" + str(i) for i in range(6)])]
        self.assertEqual(statuses.count("created"), 1)
        self.assertEqual(len(self.active()), 1)
        self.assertEqual(len(self.store.search("旧", "hr", is_active=False)), 5)
