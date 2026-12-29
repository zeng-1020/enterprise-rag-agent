"""离线评测自身的标注、计分和 SSE 协议检查，不需要网络或密钥。"""
import sys
import unittest
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_rag import (
    REPLAY, Fact, dataset, evidence_score, percentiles, summarize, validate_stream,
)


class DatasetTests(unittest.TestCase):
    def test_all_facts_are_exercised(self):
        docs, cases, facts = dataset()
        self.assertEqual((len(docs), len(cases), len(facts)), (12, 120, 96))
        self.assertEqual({key for q in cases for key in q["evidence"]}, set(facts))
        self.assertEqual(sum(len(q["evidence"]) for q in cases), 127)
        self.assertEqual(sum(q["answerable"] for q in cases), 104)
        self.assertEqual(len({q["question"] for q in cases}), 120)
        for dept in ("people", "finance", "supply", "support"):
            counts = Counter(q["type"] for q in cases if q["dept_id"] == dept)
            self.assertEqual(counts, {"lookup": 5, "paraphrase": 5, "contrast": 5,
                                      "multi": 5, "followup": 3, "partial": 3, "unanswerable": 4})

    def test_cross_document_and_followup_are_real(self):
        _, cases, facts = dataset()
        multi = [q for q in cases if q["type"] == "multi"]
        self.assertEqual(sum(len(q["relevant_doc_ids"]) > 1 for q in multi), 4)
        self.assertEqual(sum(len({(facts[k].doc, facts[k].page) for k in q["evidence"]}) > 1
                             for q in multi), 14)
        for case in cases:
            if case["type"] == "followup":
                self.assertNotEqual(case["standalone_question"], case["question"])
                self.assertEqual(case["turns"][-1], case["question"])


class ScoringTests(unittest.TestCase):
    gold = [Fact("finance", "差旅", 1, "凭票报销。"), Fact("finance", "差旅", 2, "住宿需审批。")]
    first = {"dept_id": "finance", "doc_id": "差旅", "parent_text": "凭票报销。", "text": "凭票报销。"}
    second = {"dept_id": "finance", "doc_id": "差旅", "parent_text": "住宿需审批。", "text": "住宿"}

    def test_department_document_and_full_sentence_must_match(self):
        rows = [dict(self.first, dept_id="people"), dict(self.first, doc_id="借支"),
                dict(self.first, parent_text="仅凭票"), self.first, self.second]
        result = evidence_score(self.gold, rows)
        self.assertFalse(result["hit1"])
        self.assertEqual(result["mrr5"], .25)
        self.assertEqual(result["recall3"], 0)
        self.assertTrue(result["all5"])
        self.assertFalse(result["child_all5"])

    def test_duplicate_hits_do_not_replace_missing_evidence(self):
        score = evidence_score(self.gold, [self.first] * 5 + [self.second])
        self.assertEqual(score["recall5"], .5)
        self.assertFalse(score["all5"])
        one = evidence_score(self.gold[:1], [self.first])
        self.assertEqual(summarize([score, one])["recall5"], .75)

    def test_no_candidates_and_unanswerable_are_different(self):
        score = evidence_score(self.gold, [])
        self.assertEqual(score["mrr5"], 0)
        self.assertEqual(score["recall5"], 0)
        with self.assertRaises(ValueError):
            evidence_score([], [self.first])

    def test_nearest_rank(self):
        self.assertEqual(percentiles(range(20, 0, -1)), {"p50": 10, "p95": 19})
        self.assertEqual(percentiles([]), {})


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.req = {"thread_id": "qa", "dept_id": "people"}
        self.done = {**self.req, "timed_out": False, "retry_count": 0, "is_relevant": "YES",
                     "retrieval_runs": [{"total_ms": 2, "failed_routes": []}],
                     "timing": {"first_answer_ms": 6, "total_ms": 14},
                     "citation_status": "mapped", "citations": [{"index": 1}], "invalid_citations": []}
        self.events = [("status", {}, 4), ("answer", {"delta": ""}, 7),
                       ("answer", {"delta": REPLAY[:1]}, 10), ("answer", {"delta": REPLAY[1:]}, 13),
                       ("done", self.done, 21)]

    def test_first_answer_is_distinct_from_status_and_server_timing(self):
        timings = validate_stream(self.events, self.req)
        self.assertEqual(timings, {"client_status_ms": 4, "client_answer_ms": 10,
                                   "client_done_ms": 21, "server_answer_ms": 6,
                                   "server_total_ms": 14, "retrieval_ms": 2})

    def test_incomplete_duplicate_or_failed_streams_do_not_pass(self):
        for events in (self.events[:-1], self.events + [self.events[-1]],
                       self.events + [("error", {}, 30)], self.events[1:],
                       [self.events[0], ("answer", {"delta": REPLAY}, 11), self.events[-1]]):
            with self.assertRaises(ValueError):
                validate_stream(events, self.req)

    def test_wrong_tenant_or_citation_fails(self):
        for changed in ({"dept_id": "support"}, {"thread_id": "another"},
                        {"citation_status": "invalid"}, {"citations": []}):
            events = [*self.events[:-1], ("done", {**self.done, **changed}, 21)]
            with self.assertRaises(ValueError):
                validate_stream(events, self.req)

    def test_http_success_with_server_timeout_counts_as_timeout(self):
        self.done["timed_out"] = True
        with self.assertRaises(TimeoutError):
            validate_stream(self.events, self.req)


if __name__ == "__main__":
    unittest.main()
