"""Unit tests for SandboxEnvironment, SandState, settling physics, costs, and random generator."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sandbox_puzzle import SandAction, SandState, SandboxEnvironment


class TestSandboxEnvironment(unittest.TestCase):
    def setUp(self) -> None:
        self.env = SandboxEnvironment(rows=5)

    def test_geometry_and_goal_test(self) -> None:
        empty = SandState(boxes=(0,) * 10, opened=0)
        self.assertTrue(self.env.goal_test(empty))
        non_empty = SandState(boxes=(0, 0, 0, 0, 0, 0, 0, 0, 1, 0), opened=0)
        self.assertFalse(self.env.goal_test(non_empty))

    def test_bottom_row_drain_and_auto_close(self) -> None:
        # Bottom row left box = index 8, filled with 2 units
        s0 = SandState(boxes=(0, 0, 0, 0, 0, 0, 0, 0, 2, 0), opened=0)
        act = SandAction("down", 8)
        s1 = self.env.result(s0, act)
        self.assertTrue(self.env.goal_test(s1))
        # Empty bottom door with no upstream sand must auto-close
        self.assertEqual(s1.opened, 0)
        # Cost: 1 + 2*(2 + 0) = 5
        self.assertEqual(self.env.step_cost(s0, act, s1), 5)

    def test_cascading_settling_and_non_uniform_cost(self) -> None:
        # Row above bottom (index 6) = 2, bottom (index 8) = 1
        s0 = SandState(boxes=(0, 0, 0, 0, 0, 0, 2, 0, 1, 0), opened=0)
        act = SandAction("down", 6)
        s1 = self.env.result(s0, act)
        # 1 unit flows into index 8 (now 2), 1 remains in index 6; door 6 stays open
        self.assertEqual(s1.boxes[6], 1)
        self.assertEqual(s1.boxes[8], 2)
        self.assertTrue(bool(s1.opened & (1 << 6)))
        # Cost = 1 + 2 * (2 + 1) = 7
        self.assertEqual(self.env.step_cost(s0, act, s1), 7)

        # Now open bottom door 8: both index 8 and index 6 drain completely and auto-close!
        act2 = SandAction("down", 8)
        s2 = self.env.result(s1, act2)
        self.assertTrue(self.env.goal_test(s2))
        self.assertEqual(s2.opened, 0)
        self.assertEqual(self.env.step_cost(s1, act2, s2), 1 + 2 * (2 + 0))

    def test_side_action_and_cost(self) -> None:
        s0 = SandState(boxes=(2, 0, 0, 0, 0, 0, 0, 0, 0, 0), opened=0)
        act = SandAction("side", 0)
        self.assertIn(act, self.env.valid_actions(s0))
        s1 = self.env.result(s0, act)
        self.assertEqual(s1.boxes[:2], (1, 1))
        self.assertEqual(self.env.step_cost(s0, act, s1), 1)
        # Side door no longer legal once equalized
        self.assertNotIn(act, self.env.valid_actions(s1))

    def test_illegal_moves_rejected(self) -> None:
        s0 = SandState(boxes=(1, 1, 0, 0, 0, 0, 0, 0, 0, 0), opened=0)
        with self.assertRaises(ValueError):
            self.env.result(s0, SandAction("side", 0))
        with self.assertRaises(ValueError):
            self.env.result(s0, SandAction("down", 2))

    def test_100_unique_valid_random_states(self) -> None:
        states = self.env.generate_random_states(count=100, base_seed=42)
        self.assertEqual(len(states), 100)
        self.assertEqual(len({s.boxes for s in states}), 100)
        for s in states:
            self.env.validate(s)
            self.assertFalse(self.env.goal_test(s))
            self.assertEqual(s.opened, 0)


if __name__ == "__main__":
    unittest.main()
