"""Unit tests for Uninformed, Informed, and Local search solvers."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sandbox_puzzle import SandboxEnvironment
from sandbox_puzzle.solvers import (
    AStarSolver, BFSSolver, DFSSolver, DLSSolver, GreedyBestFirstSolver,
    HillClimbingSolver, IDDFSSolver, LocalBeamSolver, RBFSSolver,
    SimulatedAnnealingSolver, UCSSolver, WeightedAStarSolver,
)


class TestAllSearchSolvers(unittest.TestCase):
    def setUp(self) -> None:
        self.env = SandboxEnvironment(rows=5)

    def _verify_solution(self, env, start, res) -> None:
        self.assertTrue(res.solved, f"{res.algorithm} failed to solve")
        s = start
        cost = 0
        for act in res.actions:
            nxt = env.result(s, act)
            cost += env.step_cost(s, act, nxt)
            s = nxt
        self.assertTrue(env.goal_test(s))
        self.assertEqual(cost, res.path_cost)

    def test_optimal_cost_agreement_ucs_astar_rbfs(self) -> None:
        env3 = SandboxEnvironment(rows=3)
        for seed in (10, 20, 30):
            s3 = env3.generate_random_state(seed=seed)
            ucs = UCSSolver(env3, max_nodes=120_000, max_time_ms=10_000).solve(s3)
            astar_cut = AStarSolver(env3, heuristic="cut_bound").solve(s3)
            astar_net = AStarSolver(env3, heuristic="network_bound").solve(s3)

            for r in (ucs, astar_cut, astar_net):
                self._verify_solution(env3, s3, r)
            self.assertEqual(ucs.path_cost, astar_cut.path_cost)
            self.assertEqual(ucs.path_cost, astar_net.path_cost)

            if seed in (10, 30):
                rbfs = RBFSSolver(env3, heuristic="network_bound").solve(s3)
                self._verify_solution(env3, s3, rbfs)
                self.assertEqual(ucs.path_cost, rbfs.path_cost)

        # Verify 5-row A* & RBFS exactness vs UCS on presets
        s5_easy = self.env.get_preset("easy")
        ucs_e = UCSSolver(self.env, max_nodes=120_000, max_time_ms=10_000).solve(s5_easy)
        astar_e = AStarSolver(self.env, heuristic="network_bound").solve(s5_easy)
        rbfs_e = RBFSSolver(self.env, heuristic="network_bound").solve(s5_easy)
        for r in (ucs_e, astar_e, rbfs_e):
            self._verify_solution(self.env, s5_easy, r)
        self.assertEqual(ucs_e.path_cost, astar_e.path_cost)
        self.assertEqual(ucs_e.path_cost, rbfs_e.path_cost)

        s5_med = self.env.get_preset("medium")
        ucs_m = UCSSolver(self.env, max_nodes=120_000, max_time_ms=10_000).solve(s5_med)
        astar_m = AStarSolver(self.env, heuristic="network_bound").solve(s5_med)
        self._verify_solution(self.env, s5_med, ucs_m)
        self._verify_solution(self.env, s5_med, astar_m)
        self.assertEqual(ucs_m.path_cost, astar_m.path_cost)

    def test_uninformed_and_greedy_and_local_solvers(self) -> None:
        s0 = self.env.get_preset("easy")
        for solver in [
            BFSSolver(self.env),
            DFSSolver(self.env),
            DLSSolver(self.env, max_depth=12),
            IDDFSSolver(self.env),
            GreedyBestFirstSolver(self.env),
            WeightedAStarSolver(self.env, weight=1.5),
            HillClimbingSolver(self.env, variant="steepest"),
            HillClimbingSolver(self.env, variant="stochastic"),
            SimulatedAnnealingSolver(self.env, max_iterations=1000),
            LocalBeamSolver(self.env, beam_width=16),
        ]:
            res = solver.solve(s0)
            if res.solved and res.actions:
                self._verify_solution(self.env, s0, res)


if __name__ == "__main__":
    unittest.main()
