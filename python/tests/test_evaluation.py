"""Unit tests for evaluation metrics and effective branching factor."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluate_report import effective_branching_factor, run_100_instance_evaluation
from sandbox_puzzle import SandboxEnvironment


class TestEvaluation(unittest.TestCase):
    def test_effective_branching_factor(self) -> None:
        self.assertEqual(effective_branching_factor(0, 0), 0.0)
        self.assertEqual(effective_branching_factor(3, 5), 1.0)
        # 1 + 2 + 4 + 8 = 15 => N=14, depth=3 => b* = 2.0
        b = effective_branching_factor(14, 3)
        self.assertAlmostEqual(b, 2.0, places=4)

    def test_mini_evaluation_summary_contract(self) -> None:
        env = SandboxEnvironment(rows=5)
        states = env.generate_random_states(count=3, base_seed=100)
        res = run_100_instance_evaluation(env, states)
        summary = res["summary"]
        self.assertEqual(summary["total_instances"], 3)
        self.assertIn("ga_success_count", summary)
        self.assertIn("ga_optimal_among_successes_pct", summary)
        self.assertIn("mean_ratio_all_100", summary)
        self.assertIn("mean_ratio_solved_only", summary)


if __name__ == "__main__":
    unittest.main()
