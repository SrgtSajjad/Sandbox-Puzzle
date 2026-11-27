"""Unit tests for Steps 2–7 of the Darwinian Genetic Algorithm."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sandbox_puzzle import SandAction, SandState, SandboxEnvironment
from sandbox_puzzle.solvers import GAConfig, GeneticAlgorithmSolver


class TestGeneticAlgorithm(unittest.TestCase):
    def setUp(self) -> None:
        self.env = SandboxEnvironment(rows=5)

    def test_path_goal_test_and_min_conflict_along_path(self) -> None:
        s0 = SandState(boxes=(0, 0, 0, 0, 0, 0, 0, 0, 1, 1))
        seq = [SandAction("down", 8), SandAction("down", 9), SandAction("down", 0)]
        self.assertTrue(self.env.path_goal_test(s0, seq))
        self.assertTrue(self.env.successful_path_test(s0, seq))
        eval_res = self.env.execute_sequence(s0, seq)
        self.assertEqual(eval_res.steps_executed, 2)  # stops right after goal
        self.assertEqual(eval_res.min_conflict_along_path, 0)

    def test_mutations_point_swap_reverse_and_lethal_modes(self) -> None:
        s0 = self.env.get_preset("easy")
        seq = [SandAction("down", 4), SandAction("down", 7), SandAction("down", 6), SandAction("down", 8)]

        for mtype in ("point", "swap", "reverse"):
            for lmode in ("resample", "zero_fitness", "repair"):
                ga = GeneticAlgorithmSolver(
                    self.env,
                    GAConfig(mutation_type=mtype, mutation_rate=1.0, lethal_mode=lmode, seed=7),
                )
                mutated = ga.mutate(seq, initial_state=s0, force=True)
                self.assertEqual(len(mutated), len(seq))
                if lmode in ("resample", "repair"):
                    self.assertFalse(self.env.execute_sequence(s0, mutated).is_lethal)

    def test_select_returns_length_n_mating_pool(self) -> None:
        s0 = self.env.get_preset("easy")
        for method in ("tournament", "roulette"):
            ga = GeneticAlgorithmSolver(
                self.env, GAConfig(population_size=20, sequence_length=12, selection_method=method, seed=42)
            )
            pop = ga.generate_population(s0)
            pool = ga.select(s0, pop)
            self.assertEqual(len(pool), 20)
            pairs = ga.pair_mating_pool(pool)
            self.assertEqual(len(pairs), 10)

    def test_ga_solves_easy_and_medium_presets(self) -> None:
        for preset in ("easy", "medium"):
            s0 = self.env.get_preset(preset)
            ga = GeneticAlgorithmSolver(
                self.env, GAConfig(population_size=60, sequence_length=24, num_generations=60, seed=42)
            )
            res = ga.solve(s0)
            self.assertTrue(res.solved, f"GA failed on preset {preset}")
            self.assertTrue(self.env.path_goal_test(s0, res.actions))


if __name__ == "__main__":
    unittest.main()
