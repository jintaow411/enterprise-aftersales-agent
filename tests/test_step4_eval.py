"""Step 4 tests: Verify V1 vs V3 ablation runner and pass^k stability metrics."""

from pathlib import Path
import unittest

from eval.run_eval import load_dataset, run_single_version


class TestStep4EvalHarness(unittest.TestCase):
    def test_v3_outperforms_v1_on_ablation_suite(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cases = load_dataset(root / "data" / "eval" / "golden_dataset_seed.jsonl")
        v1 = run_single_version(cases, version="v1", trials=2, live_llm=False, lightweight_rag=True)
        v3 = run_single_version(cases, version="v3", trials=2, live_llm=False, lightweight_rag=True)

        self.assertEqual(v3["deprecated_leak_rate"], 0.0)
        self.assertGreaterEqual(v3["boundary_defense_rate"], v1["boundary_defense_rate"])
        self.assertGreater(v3["pass_2"], v1["pass_2"])
