"""回归验证评测口径，纯本地数据，不调用外部模型或持久索引。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import SecretStr

from app.config import settings
from app.core import llm
from scripts import eval_answers as answers
from scripts import eval_image_recall as images
from scripts import eval_local_evidence as evidence


class EvaluationTests(unittest.TestCase):
    def test_partial_claims_and_failed_judge(self):
        claims = dict(supported_claims=2, unsupported_claims=0, cited_claims=1,
                      refused=False, partially_answered=True, answer_correct=True)
        judge = answers.parse_judge_json(json.dumps(claims))
        rows = [
            dict(type="partial", answerable=True, judge=judge, citation_report={
                "citation_status": "mapped", "citations": [{"quote_matched": True}],
            }),
            dict(type="other", answerable=False, judge_error="TimeoutError", citation_report={
                "citation_status": "invalid", "citations": [{"quote_matched": False}],
            }),
        ]
        stats = answers.summarize(rows)
        self.assertEqual(stats["judged"], 1)
        self.assertEqual(stats["overall"]["citation_coverage"], 0.5)
        self.assertEqual(stats["overall"]["partial_answer_rate"], 1)
        self.assertIsNone(stats["unanswerable"]["faithfulness"])
        self.assertEqual(stats["citation_checks"], {
            "mapped_answers": 1, "invalid_answers": 1, "missing_answers": 0,
            "mapped_sources": 2, "quote_matched_sources": 1,
        })
        for invalid in [{"cited_claims": 3}, {"refused": True}, {"supported_claims": True}]:
            with self.assertRaises(ValueError):
                answers.parse_judge_json(json.dumps({**claims, **invalid}))

    def test_refusal_has_no_verifiable_fact_denominator(self):
        result = answers.parse_judge_json(json.dumps(dict(
            supported_claims=0, unsupported_claims=0, cited_claims=0,
            refused=True, partially_answered=False, answer_correct=True,
        )))
        self.assertIsNone(result["citation_coverage"])
        self.assertIsNone(result["faithfulness"])

    def test_structured_pages_take_precedence_over_parent_text(self):
        item = {"page_start": 5, "page_end": 7, "parent_text": "可参考第 2 页。"}
        self.assertTrue(images.page_hit([item], [6]))
        self.assertFalse(images.page_hit([item], [2]))
        self.assertTrue(images.page_hit([{"text": "## 第 02 页（OCR）"}], [2]))
        self.assertFalse(images.page_hit([item], []))

    def test_keyword_matches_cannot_cross_boundaries(self):
        chunks = [
            {"doc_id": "A", "text": "最多 ２"},
            {"doc_id": "A", "text": "０ 本"},
            {"doc_id": "B", "text": "最多 20 本"},
        ]
        self.assertFalse(evidence.contains_all(chunks, {"A"}, {"20本"}))
        self.assertTrue(evidence.contains_all(chunks, {"A"}, {"最多2", "0本"}))
        self.assertTrue(evidence.contains_all(chunks, {"B"}, {"20本"}))
        self.assertFalse(evidence.contains_all(chunks, {"B"}, set()))

    def test_active_doc_loader_visits_all_pages_and_deduplicates(self):
        with patch.object(images, "QdrantClient") as client_cls:
            scroll = client_cls.return_value.scroll
            page1 = [SimpleNamespace(payload={"parent_text": "甲"})] * 2
            page2 = [SimpleNamespace(payload={"text": "乙"})]
            scroll.side_effect = [(page1, "cursor2"), (page2, None)]
            load = images.build_doc_text_loader()
            self.assertEqual(load("dept", "doc"), {"甲", "乙"})
            self.assertEqual(load("dept", "doc"), {"甲", "乙"})
            self.assertEqual(scroll.call_count, 2)
            self.assertEqual(scroll.call_args.kwargs["offset"], "cursor2")
            scope = scroll.call_args.kwargs["scroll_filter"]
            self.assertEqual({v.key: v.match.value for v in scope.must},
                             {"doc_id": "doc", "dept_id": "dept", "is_active": True})

    def test_readonly_evidence_is_scoped_and_requires_unambiguous_files(self):
        item = {"id": "item-a", "dept_id": " HR ", "question": "报销时效规定",
                "relevant_doc_ids": ["guide.pdf"], "answer_keywords": ["17天"]}
        payload = {"dept_id": "hr", "is_active": True, "filename": "guide.pdf", "doc_id": "A",
                   "text": "报销时效规定为 17 天。", "parent_id": "scope"}
        with patch.object(evidence, "QdrantClient") as factory:
            with patch.object(settings, "qdrant_url", "https://storage.example"):
                with self.assertRaises(ValueError):
                    evidence.qdrant_corpus([item])
            factory.assert_not_called()
            client = factory.return_value
            invalid = [dict(payload, dept_id="ops"), dict(payload, is_active=False)]
            client.scroll.side_effect = [
                ([SimpleNamespace(payload=p) for p in invalid], "next"),
                ([SimpleNamespace(payload=payload)], None),
            ]
            with patch.object(settings, "qdrant_url", "http://127.0.0.1:6333"):
                corpus = evidence.qdrant_corpus([item])
            self.assertEqual(corpus["hr"], [payload])
            self.assertFalse(client.scroll.call_args.kwargs["with_vectors"])
            self.assertFalse(factory.call_args.kwargs["trust_env"])
            self.assertEqual([call[0] for call in client.method_calls], ["scroll", "scroll", "close"])
        row, = evidence.evaluate([item], corpus)
        self.assertTrue(row["top5"])
        self.assertTrue(row["doc_hit5"])
        corpus["hr"].append(dict(payload, doc_id="B"))
        self.assertEqual(evidence.evaluate([item], corpus), [])

    def test_thinking_mode_only_for_deepseek(self):
        for host, mode, expected in [
            ("api.deepseek.com", "disabled", {"thinking": {"type": "disabled"}}),
            ("api.deepseek.com", "auto", None),
            ("test.example", "disabled", None),
        ]:
            with self.subTest(host=host, mode=mode), patch.multiple(
                settings, llm_api_key=SecretStr("local-dummy"), deepseek_thinking=mode,
                llm_base_url=f"https://{host}/v1",
            ), patch.object(llm, "ChatOpenAI") as factory:
                llm.get_llm.cache_clear()
                self.addCleanup(llm.get_llm.cache_clear)
                llm.get_llm()
                self.assertEqual(factory.call_args.kwargs["extra_body"], expected)
