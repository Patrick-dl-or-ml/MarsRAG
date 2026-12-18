"""Offline checks for input integrity, ranking, replay and service boundaries."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.archive import tokens
from backend.main import app
from backend.retrieval import METHODS, fuse, lexical_weight, rankings, similarities, texts
from evaluation.benchmark import evaluate, group, metrics
from evaluation.dataset import DATA, SNAPSHOT, load_scores, questions


class Evaluation(unittest.TestCase):
    def test_accent_and_fullwidth(self):
        self.assertEqual(list(tokens("TÉLÉMÉTRIE ＲＩＭＦＡＸ")), ["telemetrie", "rimfax"])

    def test_coverage(self):
        self.assertAlmostEqual(lexical_weight("inconnuqqxyz"), 0.05)
        self.assertAlmostEqual(lexical_weight("RIMFAX"), 0.45)
        self.assertAlmostEqual(lexical_weight("RIMFAX RIMFAX inconnuqqxyz"), 0.25)

    def test_equal_fusion_rewards_agreement_and_breaks_ties(self):
        self.assertEqual(fuse(["B", "A"], ["C", "A"], 0.5), ["A", "B", "C"])

    def test_shapes_and_rank_limits(self):
        bank = questions()
        scores = load_scores(bank)
        self.assertEqual((len(bank), len(texts())), (200, 40))
        for key, question in bank.items():
            results = rankings(question, scores[key])
            self.assertEqual(tuple(results), METHODS)
            for name in METHODS:
                self.assertEqual(len(results[name]), len(set(results[name])))
                if name != "bm25":
                    self.assertEqual(set(results[name]), set(texts()))

    def test_disjoint_query_groups(self):
        bank = questions()
        partitions = [{key[:3] for key in bank if group(key) == subset} for subset in ("dev", "test")]
        self.assertEqual([len(part) for part in partitions], [30, 10])
        self.assertFalse(set.intersection(*partitions))

    def test_reject_modified_text_or_missing_score(self):
        bank = questions()
        with self.assertRaises(ValueError):
            load_scores({**bank, "C01T": "unrelated question"})
        with tempfile.TemporaryDirectory() as folder:
            bad = json.loads(SNAPSHOT.read_text())
            del bad["scores"]["C01F"]["C02"]
            path = Path(folder) / "bad.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                load_scores(bank, path)

    def test_cosine_dimension(self):
        self.assertEqual(similarities([1, 0], {"A": [0, 1]}), {"A": 0})
        with self.assertRaises(ValueError):
            similarities([1, 0], {"A": [0]})

    def test_rank_zero_and_cutoff(self):
        self.assertEqual(metrics([1, 0, 5, 6]), {"n": 4, "hits1": 1, "hits5": 2, "mrr5": 0.3})

    def test_published_numbers(self):
        report, _ = evaluate()
        expected = json.loads((DATA.parent / "results/metrics.json").read_text())
        self.assertEqual(report, expected)


class Lab(unittest.TestCase):
    @patch.dict(os.environ, {"MARSRAG_EMBED_MODEL": ""})
    def test_offline_search(self):
        with TestClient(app) as client:
            self.assertIn("Retrieval lab", client.get("/").text)
            questions = client.get("/api/examples").json()["questions"]
            result = client.post("/api/compare", json={"query": questions["C02F"]}).json()
            self.assertEqual(result["mode"], "replay")
            self.assertEqual(result["rankings"]["dense"][0], "C02")
            self.assertEqual(result["target"], "C02")
            self.assertEqual(set(result["rankings"]), set(METHODS))
            self.assertIn("nasa.gov", result["documents"]["C02"]["source"])
            free = client.post("/api/compare", json={"query": "RIMFAX"}).json()
            self.assertEqual(free["mode"], "lexical")
            self.assertIsNone(free["target"])
            self.assertEqual(free["rankings"]["bm25"][0], "S06")
            self.assertNotIn("dense", free["rankings"])

    def test_invalid_request(self):
        with TestClient(app) as client:
            for query in ["", "  ", "A" * 241]:
                r = client.post("/api/compare", json={"query": query})
                self.assertEqual(r.status_code, 422)

    @patch.dict(os.environ, {"MARSRAG_EMBED_MODEL": "demo"})
    def test_custom_query_uses_model_without_labels(self):
        matrix = {key: [float(key == "M02"), float(key != "M02")] for key in texts()}
        with patch("backend.lab.embed", return_value=[[1, 0]]), \
                patch("backend.lab.document_vectors", return_value=matrix), TestClient(app) as client:
            data = client.post("/api/compare", json={"query": "rouler seul"}).json()
        self.assertIsNone(data["target"])
        self.assertEqual(data["mode"], "live")
        self.assertEqual(data["rankings"]["dense"][0], "M02")

    @patch.dict(os.environ, {"MARSRAG_EMBED_MODEL": "demo"})
    def test_service_error(self):
        with patch("backend.lab.embed", side_effect=ValueError("sensitive internal error")), TestClient(app) as c:
            response = c.post("/api/compare", json={"query": "custom"})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("sensitive", response.text)
