"""Local search solvers: Hill Climbing (3 variants), Simulated Annealing, Local Beam."""

from __future__ import annotations

import math
import random
import time
from typing import Optional

from ..actions import SandAction
from ..environment import SandboxEnvironment
from ..heuristics import HeuristicFn, conflict_number, get_heuristic
from ..solver_base import SearchMetrics, SearchResult, Solver
from ..state import SandState


class HillClimbingSolver(Solver):
    name = "Hill Climbing"
    category = "local"

    def __init__(self, env: SandboxEnvironment, variant: str = "steepest",
                 heuristic: str = "network_bound", max_steps: int = 500,
                 restarts: int = 20, seed: int = 42):
        super().__init__(env)
        self.variant = variant  # "steepest" | "stochastic" | "random_restart"
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.h_name = heuristic
        self.max_steps = max_steps
        self.restarts = restarts
        self.rng = random.Random(seed)

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()
        label = f"HC ({self.variant})"

        if self.variant == "random_restart":
            best_result: Optional[SearchResult] = None
            for r in range(self.restarts):
                if r == 0:
                    state = initial_state
                else:
                    state = self.env.generate_random_state(seed=self.rng.randint(0, 999999))
                res = self._climb(state, metrics, start)
                if res.solved:
                    res.algorithm = label
                    if r > 0:
                        # Random restart started from a different state; don't emit invalid actions for initial_state
                        res.actions = []
                    res.initial_state = initial_state
                    res.metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                    return res
                if best_result is None or conflict_number(res.final_state) < conflict_number(best_result.final_state):
                    best_result = res
            if best_result is not None:
                best_result.algorithm = label
                best_result.actions = []
                best_result.initial_state = initial_state
                best_result.metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                return best_result
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return self._not_found_result(initial_state, heuristic_name=self.h_name, metrics=metrics, status="local_optimum")

        res = self._climb(initial_state, metrics, start)
        res.algorithm = label
        return res

    def _climb(self, initial_state: SandState, metrics: SearchMetrics, start: float) -> SearchResult:
        state = initial_state
        cost = 0
        taken_actions: list[SandAction] = []

        for _ in range(self.max_steps):
            if self.env.goal_test(state):
                break
            actions = self.env.valid_actions(state)
            if not actions:
                break

            current_h = self.h_fn(self.env, state)
            metrics.nodes_expanded += 1

            if self.variant == "stochastic":
                improving = []
                for action in actions:
                    succ = self.env.result(state, action)
                    h = self.h_fn(self.env, succ)
                    metrics.nodes_generated += 1
                    if h < current_h:
                        improving.append((action, succ, h))
                if not improving:
                    break
                action, next_state, _ = self.rng.choice(improving)
            else:  # steepest
                best_h = current_h
                best_action = None
                best_state = None
                for action in actions:
                    succ = self.env.result(state, action)
                    h = self.h_fn(self.env, succ)
                    metrics.nodes_generated += 1
                    if h < best_h:
                        best_h = h
                        best_action = action
                        best_state = succ
                if best_action is None or best_state is None:
                    break
                action = best_action
                next_state = best_state

            cost += self.env.step_cost(state, action, next_state)
            taken_actions.append(action)
            state = next_state

        solved = self.env.goal_test(state)
        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return SearchResult(
            algorithm=f"HC ({self.variant})",
            category="local",
            status="solved" if solved else "local_optimum",
            solved=solved,
            initial_state=initial_state,
            final_state=state,
            actions=taken_actions,
            path_cost=cost,
            metrics=metrics,
            heuristic_name=self.h_name,
        )


class SimulatedAnnealingSolver(Solver):
    name = "Simulated Annealing"
    category = "local"

    def __init__(self, env: SandboxEnvironment, heuristic: str = "network_bound",
                 max_iterations: int = 3000, initial_temp: float = 50.0,
                 cooling_rate: float = 0.995, seed: int = 42):
        super().__init__(env)
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.h_name = heuristic
        self.max_iterations = max_iterations
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.rng = random.Random(seed)

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()

        state = initial_state
        cost = 0
        taken_actions: list[SandAction] = []
        current_h = self.h_fn(self.env, state)
        best_state = state
        best_h = current_h
        best_actions: list[SandAction] = []
        best_cost = 0
        temp = self.initial_temp

        for _ in range(self.max_iterations):
            if self.env.goal_test(state):
                break
            actions = self.env.valid_actions(state)
            if not actions:
                break

            action = self.rng.choice(actions)
            next_state = self.env.result(state, action)
            next_h = self.h_fn(self.env, next_state)
            metrics.nodes_expanded += 1
            metrics.nodes_generated += 1

            delta = next_h - current_h
            if delta < 0 or (temp > 0.01 and self.rng.random() < math.exp(-delta / temp)):
                step_c = self.env.step_cost(state, action, next_state)
                cost += step_c
                taken_actions.append(action)
                state = next_state
                current_h = next_h
                if current_h < best_h:
                    best_h = current_h
                    best_state = state
                    best_actions = list(taken_actions)
                    best_cost = cost

            temp *= self.cooling_rate

        solved = self.env.goal_test(state)
        if not solved and self.env.goal_test(best_state):
            state = best_state
            taken_actions = best_actions
            cost = best_cost
            solved = True
        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return SearchResult(
            algorithm="Simulated Annealing",
            category="local",
            status="solved" if solved else "local_optimum",
            solved=solved,
            initial_state=initial_state,
            final_state=state,
            actions=taken_actions,
            path_cost=cost,
            metrics=metrics,
            heuristic_name=self.h_name,
        )


class LocalBeamSolver(Solver):
    name = "Local Beam"
    category = "local"

    def __init__(self, env: SandboxEnvironment, heuristic: str = "network_bound",
                 beam_width: int = 16, max_steps: int = 200):
        super().__init__(env)
        self.h_fn: HeuristicFn = get_heuristic(heuristic)
        self.h_name = heuristic
        self.beam_width = beam_width
        self.max_steps = max_steps

    def solve(self, initial_state: SandState) -> SearchResult:
        start = time.perf_counter()
        metrics = SearchMetrics()

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult("Local Beam", "local", "solved", True, initial_state, initial_state, [], 0, metrics, self.h_name)

        beam: list[tuple[float, SandState, int, list[SandAction]]] = [
            (self.h_fn(self.env, initial_state), initial_state, 0, [])
        ]

        for _ in range(self.max_steps):
            candidates: list[tuple[float, SandState, int, list[SandAction]]] = []
            seen: set[SandState] = set()
            for _, state, cost, path in beam:
                metrics.nodes_expanded += 1
                for action in self.env.valid_actions(state):
                    succ = self.env.result(state, action)
                    if succ in seen:
                        continue
                    seen.add(succ)
                    h = self.h_fn(self.env, succ)
                    c = cost + self.env.step_cost(state, action, succ)
                    new_path = path + [action]
                    metrics.nodes_generated += 1
                    if self.env.goal_test(succ):
                        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
                        return SearchResult("Local Beam", "local", "solved", True, initial_state, succ, new_path, c, metrics, self.h_name)
                    candidates.append((h, succ, c, new_path))
            if not candidates:
                break
            candidates.sort(key=lambda x: (x[0], x[2]))
            beam = candidates[:self.beam_width]

        best = min(beam, key=lambda x: x[0]) if beam else (0, initial_state, 0, [])
        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        return SearchResult(
            algorithm="Local Beam",
            category="local",
            status="local_optimum",
            solved=False,
            initial_state=initial_state,
            final_state=best[1],
            actions=best[3],
            path_cost=best[2],
            metrics=metrics,
            heuristic_name=self.h_name,
        )
