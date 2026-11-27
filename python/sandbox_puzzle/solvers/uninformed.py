"""Uninformed (blind) search solvers: BFS, UCS, DFS, DLS, IDDFS."""

from __future__ import annotations

import time
from collections import deque
from heapq import heappop, heappush
from itertools import count
from typing import Optional

from ..environment import SandboxEnvironment
from ..solver_base import Node, SearchMetrics, SearchResult, Solver
from ..state import SandState


class BFSSolver(Solver):
    name = "BFS"
    category = "uninformed"

    def __init__(self, env: SandboxEnvironment, max_nodes: int = 100_000, max_time_ms: float = 5000.0):
        super().__init__(env)
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        root = Node(state=initial_state)
        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult("BFS", "uninformed", "solved", True, initial_state, initial_state, [], 0, metrics)

        frontier: deque[Node] = deque([root])
        visited = {initial_state}
        metrics.nodes_generated = 1

        while frontier:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break
            node = frontier.popleft()
            metrics.nodes_expanded += 1
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result(node.state, action)
                if child_state in visited:
                    continue
                visited.add(child_state)
                cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                child = Node(state=child_state, parent=node, action=action, path_cost=cost, depth=node.depth + 1)
                metrics.nodes_generated += 1
                if self.env.goal_test(child_state):
                    actions, states = child.reconstruct_path()
                    metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                    return SearchResult("BFS", "uninformed", "solved", True, initial_state, child_state, actions, cost, metrics)
                frontier.append(child)
            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, metrics=metrics, status="limit")


class UCSSolver(Solver):
    name = "UCS"
    category = "uninformed"

    def __init__(self, env: SandboxEnvironment, max_nodes: int = 100_000, max_time_ms: float = 5000.0):
        super().__init__(env)
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        serial = count()
        root = Node(state=initial_state)

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult("UCS", "uninformed", "solved", True, initial_state, initial_state, [], 0, metrics)

        frontier: list[tuple[int, int, Node]] = [(0, next(serial), root)]
        best_cost: dict[SandState, int] = {initial_state: 0}
        metrics.nodes_generated = 1

        while frontier:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break
            current_cost, _, node = heappop(frontier)
            if current_cost != best_cost.get(node.state):
                continue
            if self.env.goal_test(node.state):
                actions, _ = node.reconstruct_path()
                metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                return SearchResult("UCS", "uninformed", "solved", True, initial_state, node.state, actions, node.path_cost, metrics)
            metrics.nodes_expanded += 1
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result(node.state, action)
                child_cost = current_cost + self.env.step_cost(node.state, action, child_state)
                if child_cost >= best_cost.get(child_state, float("inf")):
                    continue
                best_cost[child_state] = child_cost
                child = Node(state=child_state, parent=node, action=action, path_cost=child_cost, depth=node.depth + 1)
                metrics.nodes_generated += 1
                heappush(frontier, (child_cost, next(serial), child))
            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, metrics=metrics, status="limit")


class DFSSolver(Solver):
    name = "DFS"
    category = "uninformed"

    def __init__(self, env: SandboxEnvironment, max_nodes: int = 100_000, max_time_ms: float = 5000.0):
        super().__init__(env)
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        root = Node(state=initial_state)
        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult("DFS", "uninformed", "solved", True, initial_state, initial_state, [], 0, metrics)

        frontier = [root]
        visited = {initial_state}
        metrics.nodes_generated = 1

        while frontier:
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break
            node = frontier.pop()
            metrics.nodes_expanded += 1
            for action in reversed(self.env.valid_actions(node.state)):
                child_state = self.env.result(node.state, action)
                if child_state in visited:
                    continue
                visited.add(child_state)
                cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                child = Node(state=child_state, parent=node, action=action, path_cost=cost, depth=node.depth + 1)
                metrics.nodes_generated += 1
                if self.env.goal_test(child_state):
                    actions, _ = child.reconstruct_path()
                    metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                    return SearchResult("DFS", "uninformed", "solved", True, initial_state, child_state, actions, cost, metrics)
                frontier.append(child)
            metrics.max_frontier_size = max(metrics.max_frontier_size, len(frontier))

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, metrics=metrics, status="limit")


class DLSSolver(Solver):
    name = "DLS"
    category = "uninformed"

    def __init__(self, env: SandboxEnvironment, max_depth: int = 20, max_time_ms: float = 5000.0):
        super().__init__(env)
        self.max_depth = max_depth
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        metrics.nodes_generated = 1
        cutoff_occurred = False

        def dls(node: Node, limit: int) -> Optional[Node]:
            nonlocal cutoff_occurred
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                return None
            if self.env.goal_test(node.state):
                return node
            if limit == 0:
                cutoff_occurred = True
                return None
            metrics.nodes_expanded += 1
            for action in self.env.valid_actions(node.state):
                child_state = self.env.result(node.state, action)
                cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                child = Node(state=child_state, parent=node, action=action, path_cost=cost, depth=node.depth + 1)
                metrics.nodes_generated += 1
                result = dls(child, limit - 1)
                if result is not None:
                    return result
            return None

        root = Node(state=initial_state)
        found = dls(root, self.max_depth)
        metrics.elapsed_ms = (time.perf_counter() - start) * 1000

        if found is not None:
            actions, _ = found.reconstruct_path()
            return SearchResult("DLS", "uninformed", "solved", True, initial_state, found.state, actions, found.path_cost, metrics)
        status = "limit" if cutoff_occurred else "not_found"
        return self._not_found_result(initial_state, metrics=metrics, status=status)


class IDDFSSolver(Solver):
    name = "IDDFS"
    category = "uninformed"

    def __init__(self, env: SandboxEnvironment, max_depth: int = 50, max_nodes: int = 200_000, max_time_ms: float = 10000.0):
        super().__init__(env)
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.max_time_ms = max_time_ms

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult("IDDFS", "uninformed", "solved", True, initial_state, initial_state, [], 0, metrics)

        for depth_limit in range(self.max_depth + 1):
            if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                break
            if metrics.nodes_expanded >= self.max_nodes:
                break

            cutoff = False

            def visit(node: Node, remaining: int, path: set[SandState]) -> Optional[Node]:
                nonlocal cutoff
                if (time.perf_counter() - start) * 1000 > self.max_time_ms:
                    return None
                if metrics.nodes_expanded >= self.max_nodes:
                    return None
                if self.env.goal_test(node.state):
                    return node
                if remaining == 0:
                    cutoff = True
                    return None
                metrics.nodes_expanded += 1
                for action in self.env.valid_actions(node.state):
                    child_state = self.env.result(node.state, action)
                    if child_state in path:
                        continue
                    cost = node.path_cost + self.env.step_cost(node.state, action, child_state)
                    child = Node(state=child_state, parent=node, action=action, path_cost=cost, depth=node.depth + 1)
                    metrics.nodes_generated += 1
                    path.add(child_state)
                    found = visit(child, remaining - 1, path)
                    path.remove(child_state)
                    if found is not None:
                        return found
                return None

            root = Node(state=initial_state)
            found = visit(root, depth_limit, {initial_state})
            if found is not None:
                actions, _ = found.reconstruct_path()
                metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                return SearchResult("IDDFS", "uninformed", "solved", True, initial_state, found.state, actions, found.path_cost, metrics)
            if not cutoff:
                break

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return self._not_found_result(initial_state, metrics=metrics, status="limit")
