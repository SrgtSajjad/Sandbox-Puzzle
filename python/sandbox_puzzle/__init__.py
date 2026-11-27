"""Sandbox Puzzle — Two-Column Sand-Door Puzzle OOP Engine."""

from .state import SandState
from .actions import SandAction, action_universe
from .environment import SandboxEnvironment
from .heuristics import (
    conflict_number,
    cut_bound,
    network_bound,
    FitnessConfig,
    FitnessResult,
    Evaluator,
)
from .solver_base import SearchMetrics, SearchResult, Solver, Node

__all__ = [
    "SandState",
    "SandAction",
    "action_universe",
    "SandboxEnvironment",
    "conflict_number",
    "cut_bound",
    "network_bound",
    "FitnessConfig",
    "FitnessResult",
    "Evaluator",
    "SearchMetrics",
    "SearchResult",
    "Solver",
    "Node",
]
