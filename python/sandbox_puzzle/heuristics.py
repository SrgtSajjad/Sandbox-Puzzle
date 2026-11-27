"""Admissible heuristics, conflict metrics, and GA fitness evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .actions import SandAction
from .environment import SandboxEnvironment, SequenceEvaluation
from .state import SandState


# ---------------------------------------------------------------------------
# Conflict number  (Step 4)
# ---------------------------------------------------------------------------

def conflict_number(state: SandState) -> int:
    """Composite goal-conflict metric for the Sandbox puzzle.

    ``conflict_number(s) = remaining_sand_units + remaining_nonempty_boxes``

    **Property:** ``conflict_number(s) == 0  ⇔  goal_test(s) == True``.
    """
    return sum(state.boxes) + sum(1 for b in state.boxes if b > 0)


def sand_units_metric(state: SandState) -> int:
    """Simple remaining-sand metric: sum(boxes).  Zero iff goal."""
    return sum(state.boxes)


# ---------------------------------------------------------------------------
# State-space admissible heuristics  (for A*, RBFS, Weighted A*)
# ---------------------------------------------------------------------------

def cut_bound(env: SandboxEnvironment, state: SandState) -> int:
    """Admissible lower bound: 3 * (one new vertical opening per sand-bearing closed cut).

    Every ``down(i)`` action requires ``boxes[i] >= 1``, so each newly opened
    vertical door costs at least ``1 + 2*(1 + 0) = 3``.
    """
    sand_above = 0
    bound = 0
    for row in range(env.rows):
        sand_above += state.boxes[2 * row] + state.boxes[2 * row + 1]
        if sand_above and not ((state.opened >> (2 * row)) & 3):
            bound += 3
    return bound


def network_bound(env: SandboxEnvironment, state: SandState) -> int:
    """Admissible DP relaxation over row-to-row sand routing.

    Solves a relaxed minimum-cost network flow from top to bottom, charging
    ``1`` per side gate and ``3`` (minimum possible ``down`` step_cost) per
    newly opened vertical door.  Strictly dominates ``cut_bound``.
    """
    costs: dict[int, int] = {0: 0}
    for row in range(env.rows):
        source = int(bool(state.boxes[2 * row])) | (
            int(bool(state.boxes[2 * row + 1])) << 1
        )
        opened_pair = (state.opened >> (2 * row)) & 3
        next_costs: dict[int, int] = {}
        for incoming, partial_cost in costs.items():
            required = incoming | source
            choices: list[tuple[int, int]] = [(required, 0)]
            if required:
                choices.extend((outgoing, 1) for outgoing in (1, 2, 3))
            for outgoing, side_cost in choices:
                vertical_cost = 3 * (outgoing & ~opened_pair).bit_count()
                candidate = partial_cost + side_cost + vertical_cost
                if outgoing not in next_costs or candidate < next_costs[outgoing]:
                    next_costs[outgoing] = candidate
        costs = next_costs
    return min(costs.values()) if costs else 0


HeuristicFn = Callable[[SandboxEnvironment, SandState], int]

HEURISTIC_REGISTRY: dict[str, HeuristicFn] = {
    "cut_bound": cut_bound,
    "network_bound": network_bound,
}


def get_heuristic(name: str) -> HeuristicFn:
    key = name.lower()
    if key not in HEURISTIC_REGISTRY:
        raise ValueError(
            f"Unknown heuristic {name!r}. Available: {list(HEURISTIC_REGISTRY)}"
        )
    return HEURISTIC_REGISTRY[key]


# ---------------------------------------------------------------------------
# GA Fitness  (Steps 4–5)
# ---------------------------------------------------------------------------

SCALE_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "linear": lambda x: x,
    "sqrt": lambda x: math.sqrt(max(0.0, x)),
    "log": lambda x: math.log1p(max(0.0, x)),
}


@dataclass(frozen=True, slots=True)
class FitnessConfig:
    """Hyperparameters governing the GA piecewise fitness function."""

    large_constant: float = 10000.0
    base_constant: float = 2000.0
    w1: float = 40.0           # weight on min_conflict_along_path
    w2: float = 1.0            # weight on path_cost
    w_inv: float = 10.0        # weight on invalid_moves
    scale_mode: str = "linear"  # "linear" | "sqrt" | "log"
    heuristic_name: str = "network_bound"


@dataclass(frozen=True, slots=True)
class FitnessResult:
    """Detailed evaluation and scalar fitness score of an action sequence."""

    fitness: float
    evaluation: SequenceEvaluation


class Evaluator:
    """Encapsulates conflict metrics and GA sequence fitness evaluation."""

    def __init__(
        self,
        environment: SandboxEnvironment,
        fitness_config: Optional[FitnessConfig] = None,
    ) -> None:
        self.env = environment
        self.config = fitness_config or FitnessConfig()
        self.heuristic_fn = get_heuristic(self.config.heuristic_name)
        self.scale_fn = SCALE_FUNCTIONS[self.config.scale_mode]

    def evaluate_sequence(
        self,
        initial_state: SandState,
        sequence: Sequence[SandAction],
        record_trajectory: bool = False,
    ) -> SequenceEvaluation:
        return self.env.execute_sequence(
            initial_state,
            sequence,
            conflict_fn=conflict_number,
            record_trajectory=record_trajectory,
        )

    def fitness(
        self,
        initial_state: SandState,
        sequence: Sequence[SandAction],
        record_trajectory: bool = False,
    ) -> FitnessResult:
        """Compute Darwinian GA fitness (piecewise, Step 5).

        - Solved (``path_goal_test == True``):
          ``LARGE_CONSTANT - path_cost``
        - Unsolved:
          ``max(1.0, BASE_CONSTANT - w1*f(min_conflict) - w2*g(path_cost) - w_inv*invalid_moves)``
        """
        eval_res = self.evaluate_sequence(
            initial_state, sequence, record_trajectory=record_trajectory
        )
        cfg = self.config
        sf = self.scale_fn

        if eval_res.solved:
            score = cfg.large_constant - float(eval_res.path_cost)
        else:
            penalty = (
                cfg.w1 * sf(float(eval_res.min_conflict_along_path))
                + cfg.w2 * sf(float(eval_res.path_cost))
                + cfg.w_inv * eval_res.invalid_moves
            )
            score = max(1.0, cfg.base_constant - penalty)

        return FitnessResult(fitness=score, evaluation=eval_res)
