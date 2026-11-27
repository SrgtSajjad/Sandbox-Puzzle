"""Abstract Solver interface, search Node, and standardized result telemetry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from .actions import SandAction
from .environment import SandboxEnvironment
from .state import SandState


@dataclass(slots=True)
class Node:
    """Search tree node for state-space algorithms."""

    state: SandState
    parent: Optional[Node] = None
    action: Optional[SandAction] = None
    path_cost: int = 0
    depth: int = 0
    f_score: float = 0.0
    h_score: float = 0.0

    def reconstruct_path(self) -> tuple[list[SandAction], list[SandState]]:
        """Walk up parent pointers to reconstruct the action/state path."""
        actions: list[SandAction] = []
        states: list[SandState] = []
        node: Optional[Node] = self
        while node is not None:
            states.append(node.state)
            if node.action is not None:
                actions.append(node.action)
            node = node.parent
        actions.reverse()
        states.reverse()
        return actions, states


@dataclass(slots=True)
class SearchMetrics:
    """Telemetry collected during a search or metaheuristic run."""

    nodes_expanded: int = 0
    nodes_generated: int = 0
    max_frontier_size: int = 0
    elapsed_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResult:
    """Unified output structure returned by all Sandbox Puzzle solvers."""

    algorithm: str
    category: str
    status: str  # "solved", "limit", "local_optimum", "not_found"
    solved: bool
    initial_state: SandState
    final_state: SandState
    actions: list[SandAction]
    path_cost: int
    metrics: SearchMetrics
    heuristic_name: Optional[str] = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "category": self.category,
            "status": self.status,
            "solved": self.solved,
            "initial_boxes": list(self.initial_state.boxes),
            "final_boxes": list(self.final_state.boxes),
            "actions": [a.code() for a in self.actions],
            "path_cost": self.path_cost,
            "heuristic_name": self.heuristic_name,
            "metrics": {
                "nodes_expanded": self.metrics.nodes_expanded,
                "nodes_generated": self.metrics.nodes_generated,
                "max_frontier_size": self.metrics.max_frontier_size,
                "elapsed_ms": round(self.metrics.elapsed_ms, 3),
                "extra": self.metrics.extra,
            },
            "history": self.history,
        }


class Solver(ABC):
    """Abstract base class for all Sandbox Puzzle solvers."""

    name: str = "BaseSolver"
    category: str = "abstract"

    def __init__(self, environment: SandboxEnvironment) -> None:
        self.env = environment

    @abstractmethod
    def solve(self, initial_state: SandState) -> SearchResult:
        """Execute search from *initial_state* and return a SearchResult."""

    def _not_found_result(
        self,
        initial_state: SandState,
        heuristic_name: Optional[str] = None,
        metrics: Optional[SearchMetrics] = None,
        status: str = "not_found",
    ) -> SearchResult:
        return SearchResult(
            algorithm=self.name,
            category=self.category,
            status=status,
            solved=False,
            initial_state=initial_state,
            final_state=initial_state,
            actions=[],
            path_cost=0,
            metrics=metrics or SearchMetrics(),
            heuristic_name=heuristic_name,
        )
