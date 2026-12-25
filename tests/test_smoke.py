from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kgqa.data import ACTIONS, gold_sequences, load_graph, load_samples, sequences_to_answers  # noqa: E402
from kgqa.features import build_candidates, load_guidance  # noqa: E402
from kgqa.pipeline import (  # noqa: E402
    ABSTAIN_THRESHOLD,
    CALIBRATION_TEMPERATURE,
    FINAL_WEIGHTS,
    PreparedCase,
    build_retriever,
    predict_pool,
    search_case,
)
from kgqa.search import dot  # noqa: E402


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph()
        cls.samples = load_samples("dev_opt")
        cls.retriever = build_retriever(cls.graph, 400)
        cls.guidance = load_guidance("dev_opt")
        cls.case = PreparedCase(
            cls.samples[0],
            build_candidates(cls.graph, cls.samples[0], cls.guidance[cls.samples[0]["id"]], cls.retriever),
            cls.guidance[cls.samples[0]["id"]],
        )

    def test_graph_and_actions(self):
        self.assertEqual(len(ACTIONS), 14)
        self.assertGreater(len(self.graph.entities), 40000)
        self.assertIn("Adam Brooks", self.graph.entities)

    def test_gold_paths_exist(self):
        s = self.samples[0]
        self.assertTrue(gold_sequences(self.graph, s))
        for seq in gold_sequences(self.graph, s):
            self.assertTrue(sequences_to_answers(self.graph, s["topic"], {seq}))

    def test_trace_and_prediction(self):
        tr = search_case(self.case)
        self.assertTrue(tr.pool)
        self.assertTrue(tr.astar.sequences)
        self.assertTrue(tr.mcts is not None and tr.mcts.sequences)
        p = predict_pool(tr.pool, FINAL_WEIGHTS, temperature=CALIBRATION_TEMPERATURE, threshold=ABSTAIN_THRESHOLD)
        self.assertGreaterEqual(p["confidence"], 0.0)
        self.assertLessEqual(p["confidence"], 1.0)
        self.assertIsInstance(p["abstain"], bool)
        self.assertGreaterEqual(dot(p["choice"].features, FINAL_WEIGHTS), 0.0)

    def test_no_test_rows_in_training_memory(self):
        memory = load_samples("train_memory")
        test = load_samples("test")
        self.assertFalse({x["id"] for x in memory} & {x["id"] for x in test})


if __name__ == "__main__":
    unittest.main()
