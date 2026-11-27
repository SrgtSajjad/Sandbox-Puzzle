"""Unit tests for heuristics, conflict_number, admissibility, and piecewise fitness."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sandbox_puzzle import Evaluator, FitnessConfig, SandAction, SandState, SandboxEnvironment, conflict_number, cut_bound, network_bound
from sandbox_puzzle.solvers import AStarSolver, UCSSolver


class TestHeuristicsAndFitness(unittest.TestCase):
    def setUp(self) -> None:
        self.env = SandboxEnvironment(rows=5)

    def test_conflict_number_iff_goal(self) -> None:
        empty = SandState(boxes=(0,) * 10)
        self.assertEqual(conflict_number(empty), 0)
        for seed in range(20):
            s = self.env.generate_random_state(seed=seed)
            self.assertGreater(conflict_number(s), 0)

    def test_admissibility_and_dominance_against_ucs(self) -> None:
        env4 = SandboxEnvironment(rows=4)
        for seed in range(1, 11):
            s = env4.generate_random_state(seed=seed)
            ucs_res = UCSSolver(env4, max_nodes=120_000, max_time_ms=10_000).solve(s)
            self.assertTrue(ucs_res.solved)
            h_cut = cut_bound(env4, s)
            h_net = network_bound(env4, s)
            self.assertLessEqual(h_cut, h_net)
            self.assertLessEqual(h_net, ucs_res.path_cost)

        # Also check 5-row presets
        for preset in ("easy", "medium"):
            s = self.env.get_preset(preset)
            opt = AStarSolver(self.env, heuristic="network_bound").solve(s)
            self.assertTrue(opt.solved)
            self.assertLessEqual(cut_bound(self.env, s), network_bound(self.env, s))
            self.assertLessEqual(network_bound(self.env, s), opt.path_cost)

    def test_piecewise_fitness_and_scaling_modes(self) -> None:
        s0 = SandState(boxes=(0, 0, 0, 0, 0, 0, 0, 0, 2, 0))
        solved_seq = [SandAction("down", 8), SandAction("down", 0)]
        unsolved_seq = [SandAction("down", 0)]

        for mode in ("linear", "sqrt", "log"):
            ev = Evaluator(self.env, FitnessConfig(scale_mode=mode))
            res_solved = ev.fitness(s0, solved_seq)
            res_unsolved = ev.fitness(s0, unsolved_seq)
            self.assertTrue(res_solved.evaluation.solved)
            self.assertEqual(res_solved.evaluation.steps_executed, 1)  # early halt
            self.assertFalse(res_unsolved.evaluation.solved)
            self.assertGreater(res_solved.fitness, res_unsolved.fitness)


if __name__ == "__main__":
    unittest.main()
