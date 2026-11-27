"""Informed search solvers: Greedy Best-First, A*, RBFS, Weighted A*."""

from __future__ import annotations

import time
from heapq import heappop, heappush
from itertools import count
from typing import Optional

from ..environment import SandboxEnvironment
from ..heuristics import HeuristicFn, get_heuristic, network_bound
from ..solver_base import Node, SearchMetrics, SearchResult, Solver
from ..state import SandState


class GreedyBestFirstSolver(Solver):
    name = "Greedy Best-First"
    category = "informed"

    def __init__(self, env: SandboxEnvironment, heuristic: str = "network_bound",
                 max_nodes: int = 100_000, max_time_ms: float = 5000.0):
        super().__init__(env)
        self.h_name = heuristic
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        serial = count()

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult(self.name, self.category, "solved", True, initial_state, initial_state, [], 0, metrics, self.h_name)

        root = Node(state=initial_state, h_score=self.h_fn(self.env, initial_state))
        frontier: list[tuple[float, int, Node]] = [(root.h_score, next(serial), root)]
        visited: set[SandState] = {initial_state}
        metrics.nodes_generated = 1

        while frontier:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break
            _, _, node = heappop(frontier)
            if self.env.goal_test(node.state):
                actions, _ = node.reconstruct_path()
                metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                return SearchResult(self.name, self.category, "solved", True, initial_state, node.state, actions, node.path_cost, metrics, self.h_name)
            metrics.nodes_expanded += 1
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result(node.state, action)
                if child_state in visited:
                    continue
                visited.add(child_state)
                cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                h = self.h_fn(self.env, child_state)
                child = Node(state=child_state, parent=node, action=action, path_cost=cost, depth=node.depth + 1, h_score=h)
                metrics.nodes_generated += 1
                heappush(frontier, (h, next(serial), child))
            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, heuristic_name=self.h_name, metrics=metrics, status="limit")


def _canonical_key(state: SandState) -> tuple[tuple[int, ...], int]:
    """Exploit left-right column mirror symmetry for exact A* state deduplication."""
    n = len(state.boxes)
    m_boxes = tuple(state.boxes[i ^ 1] for i in range(n))
    m_opened = 0
    for i in range(n):
        if state.opened & (1 << i):
            m_opened |= 1 << (i ^ 1)
    k1 = (state.boxes, state.opened)
    k2 = (m_boxes, m_opened)
    return k1 if k1 <= k2 else k2


class AStarSolver(Solver):
    name = "A*"
    category = "informed"

    def __init__(self, env: SandboxEnvironment, heuristic: str = "network_bound",
                 max_nodes: int = 300_000, max_time_ms: float = 20000.0,
                 use_symmetry: bool = True):
        super().__init__(env)
        self.h_name = heuristic
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms
        self.use_symmetry = use_symmetry

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        serial = count()

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult(self.name, self.category, "solved", True, initial_state, initial_state, [], 0, metrics, self.h_name)

        key_fn = _canonical_key if self.use_symmetry else (lambda s: s)
        h0 = self.h_fn(self.env, initial_state)
        root = Node(state=initial_state, h_score=h0, f_score=h0)
        frontier: list[tuple[float, int, int, Node]] = [(h0, 0, next(serial), root)]
        best_cost: dict[object, int] = {key_fn(initial_state): 0}
        metrics.nodes_generated = 1

        while frontier:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break
            f, _, _, node = heappop(frontier)
            if node.path_cost != best_cost.get(key_fn(node.state)):
                continue
            if self.env.goal_test(node.state):
                actions, _ = node.reconstruct_path()
                metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                return SearchResult(self.name, self.category, "solved", True, initial_state, node.state, actions, node.path_cost, metrics, self.h_name)
            metrics.nodes_expanded += 1
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result_fast(node.state, action)
                child_cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                ckey = key_fn(child_state)
                if child_cost >= best_cost.get(ckey, float("inf")):
                    continue
                best_cost[ckey] = child_cost
                h = self.h_fn(self.env, child_state)
                f_val = child_cost + h
                child = Node(state=child_state, parent=node, action=action, path_cost=child_cost, depth=node.depth + 1, h_score=h, f_score=f_val)
                metrics.nodes_generated += 1
                heappush(frontier, (f_val, -child_cost, next(serial), child))
            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, heuristic_name=self.h_name, metrics=metrics, status="limit")


class WeightedAStarSolver(Solver):
    name = "Weighted A*"
    category = "informed"

    def __init__(self, env: SandboxEnvironment, heuristic: str = "network_bound",
                 weight: float = 1.5, max_nodes: int = 200_000, max_time_ms: float = 10000.0):
        super().__init__(env)
        self.h_name = heuristic
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.weight = weight
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        serial = count()
        label = f"Weighted A* (w={self.weight})"

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult(label, self.category, "solved", True, initial_state, initial_state, [], 0, metrics, self.h_name)

        h0 = self.h_fn(self.env, initial_state)
        root = Node(state=initial_state, h_score=h0, f_score=self.weight * h0)
        frontier: list[tuple[float, int, int, Node]] = [(root.f_score, 0, next(serial), root)]
        best_cost: dict[SandState, int] = {initial_state: 0}
        metrics.nodes_generated = 1

        while frontier:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break
            _, _, _, node = heappop(frontier)
            if node.path_cost != best_cost.get(node.state):
                continue
            if self.env.goal_test(node.state):
                actions, _ = node.reconstruct_path()
                metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                return SearchResult(label, self.category, "solved", True, initial_state, node.state, actions, node.path_cost, metrics, self.h_name)
            metrics.nodes_expanded += 1
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result_fast(node.state, action)
                child_cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                if child_cost >= best_cost.get(child_state, float("inf")):
                    continue
                best_cost[child_state] = child_cost
                h = self.h_fn(self.env, child_state)
                f_val = child_cost + self.weight * h
                child = Node(state=child_state, parent=node, action=action, path_cost=child_cost, depth=node.depth + 1, h_score=h, f_score=f_val)
                metrics.nodes_generated += 1
                heappush(frontier, (f_val, -child_cost, next(serial), child))
            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, heuristic_name=self.h_name, metrics=metrics, status="limit")


class RBFSSolver(Solver):
    name = "RBFS"
    category = "informed"

    def __init__(self, env: SandboxEnvironment, heuristic: str = "network_bound",
                 max_nodes: int = 200_000, max_time_ms: float = 10000.0):
        super().__init__(env)
        self.h_name = heuristic
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult(self.name, self.category, "solved", True, initial_state, initial_state, [], 0, metrics, self.h_name)

        h0 = self.h_fn(self.env, initial_state)
        root = Node(state=initial_state, f_score=h0, h_score=h0)
        path = {initial_state}
        metrics.nodes_generated = 1

        def rbfs(node: Node, f_limit: float) -> tuple[Optional[Node], float]:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                return None, float("inf")
            if metrics.nodes_expanded >= self.max_nodes:
                return None, float("inf")
            if self.env.goal_test(node.state):
                return node, node.f_score

            metrics.nodes_expanded += 1
            successors: list[Node] = []
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result(node.state, action)
                if child_state in path:
                    continue
                cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                h = self.h_fn(self.env, child_state)
                f_val = max(cost + h, node.f_score)
                child = Node(state=child_state, parent=node, action=action, path_cost=cost, depth=node.depth + 1, f_score=f_val, h_score=h)
                metrics.nodes_generated += 1
                successors.append(child)
            if not successors:
                return None, float("inf")

            while True:
                if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                    return None, float("inf")
                if metrics.nodes_expanded >= self.max_nodes:
                    return None, float("inf")
                successors.sort(key=lambda n: n.f_score)
                best = successors[0]
                if best.f_score > f_limit or best.f_score == float("inf"):
                    return None, best.f_score
                alternative = successors[1].f_score if len(successors) > 1 else float("inf")
                path.add(best.state)
                found, backed_up = rbfs(best, min(f_limit, alternative))
                path.discard(best.state)
                if found is not None:
                    return found, backed_up
                best.f_score = backed_up

        found, _ = rbfs(root, float("inf"))
        metrics.elapsed_ms = (time.perf_counter() - start) * 1000

        if found is not None:
            actions, _ = found.reconstruct_path()
            return SearchResult(self.name, self.category, "solved", True, initial_state, found.state, actions, found.path_cost, metrics, self.h_name)
        return self._not_found_result(initial_state, heuristic_name=self.h_name, metrics=metrics, status="limit")
