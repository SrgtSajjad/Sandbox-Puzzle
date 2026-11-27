"""Darwinian Genetic Algorithm solver (Steps 2–7) for the Sandbox Puzzle."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..actions import SandAction, action_universe
from ..environment import SandboxEnvironment
from ..heuristics import Evaluator, FitnessConfig, FitnessResult
from ..solver_base import SearchMetrics, SearchResult, Solver
from ..state import SandState


@dataclass(slots=True)
class GAConfig:
    """Hyperparameters for the fixed-length action-sequence Genetic Algorithm."""

    population_size: int = 80
    sequence_length: int = 28
    num_generations: int = 120
    mutation_rate: float = 0.25
    crossover_rate: float = 0.85
    crossover_type: str = "two_point"      # "single_point" | "two_point"
    mutation_type: str = "point"            # "point" | "swap" | "reverse"
    selection_method: str = "tournament"    # "roulette" | "tournament"
    tournament_k: int = 4
    elitism_count: int = 2
    lethal_mode: str = "resample"           # "resample" | "zero_fitness" | "repair"
    stagnation_patience: int = 25           # gens to keep optimising cost after first solve
    seed: int = 42
    fitness_config: FitnessConfig = field(default_factory=FitnessConfig)


class GeneticAlgorithmSolver(Solver):
    """Darwinian Genetic Algorithm evolving fixed-length action sequences.

    Implements Steps 2–7 of the Genetic Algorithm assignment specification.
    """

    name = "Genetic Algorithm"
    category = "evolutionary"

    def __init__(
        self,
        environment: SandboxEnvironment,
        config: Optional[GAConfig] = None,
    ) -> None:
        super().__init__(environment)
        self.config = config or GAConfig()
        self.evaluator = Evaluator(environment, self.config.fitness_config)
        self.rng = random.Random(self.config.seed)
        self._all_actions = action_universe(environment.rows)

    # ---- Step 2: Chromosome Representation & Initial Population ----

    def _valid_random_sequence(self, initial_state: SandState) -> list[SandAction]:
        """Generate a valid fixed-length sequence of length L by sampling legal moves."""
        seq: list[SandAction] = []
        state = initial_state
        for _ in range(self.config.sequence_length):
            if self.env.goal_test(state):
                seq.append(self.rng.choice(self._all_actions))
                continue
            legal = self.env.valid_actions(state)
            if not legal:
                seq.append(self.rng.choice(self._all_actions))
                continue
            act = self.rng.choice(legal)
            seq.append(act)
            state = self.env.result_fast(state, act)
        return seq

    def generate_population(self, initial_state: SandState) -> list[list[SandAction]]:
        """Step 2: Create ``population_size`` valid random action sequences of length L."""
        return [
            self._valid_random_sequence(initial_state)
            for _ in range(self.config.population_size)
        ]

    # ---- Steps 3–5: Fitness Evaluation ----

    def fitness(self, initial_state: SandState, sequence: Sequence[SandAction]) -> FitnessResult:
        """Step 5: Evaluate a chromosome using the piecewise fitness function."""
        result = self.evaluator.fitness(initial_state, sequence)
        if result.evaluation.is_lethal and self.config.lethal_mode == "zero_fitness":
            return FitnessResult(fitness=0.0, evaluation=result.evaluation)
        return result

    # ---- Step 7: Selection (Mating Pool of Length N) ----

    def _roulette_pick_index(self, scores: list[float]) -> int:
        """Fitness-proportionate roulette wheel selection via normalized probability sum."""
        min_score = min(scores)
        shift = (1.0 - min_score) if min_score <= 0.0 else 0.0
        weights = [max(0.0, s + shift) for s in scores]
        total = sum(weights)
        if total <= 0.0:
            return self.rng.randrange(len(scores))
        threshold = self.rng.random() * total
        cumulative = 0.0
        for idx, w in enumerate(weights):
            cumulative += w
            if cumulative >= threshold:
                return idx
        return len(weights) - 1

    def _tournament_pick_index(self, scores: list[float]) -> int:
        """k-Tournament selection (default k=4)."""
        k = min(max(1, self.config.tournament_k), len(scores))
        candidates = self.rng.sample(range(len(scores)), k)
        return max(candidates, key=lambda i: scores[i])

    def select(
        self,
        initial_state: SandState,
        population: Sequence[Sequence[SandAction]],
        evaluated: Optional[Sequence[FitnessResult]] = None,
    ) -> list[list[SandAction]]:
        """Step 7: Build a mating pool of exact length N (allowing duplicates).

        Calls ``fitness()`` internally when ``evaluated`` is not provided.
        Consecutive pairs ``(pool[0], pool[1]), (pool[2], pool[3]), ...`` form
        ``N // 2`` parent pairs for crossover.
        """
        results = list(evaluated) if evaluated is not None else [
            self.fitness(initial_state, seq) for seq in population
        ]
        scores = [r.fitness for r in results]
        n = len(population)
        method = self.config.selection_method.lower()
        if method == "tournament":
            pick = self._tournament_pick_index
        elif method == "roulette":
            pick = self._roulette_pick_index
        else:
            raise ValueError(f"Unknown selection method: {self.config.selection_method!r}")

        return [list(population[pick(scores)]) for _ in range(n)]

    @staticmethod
    def pair_mating_pool(pool: Sequence[Sequence[SandAction]]) -> list[tuple[list[SandAction], list[SandAction]]]:
        """Pair consecutive mating-pool members: (pool[0], pool[1]), (pool[2], pool[3]), ..."""
        return [(list(pool[i]), list(pool[i + 1])) for i in range(0, len(pool) - 1, 2)]

    # ---- Step 6: Crossover & Mutation (with Lethal Mutation Handling) ----

    def _raw_crossover(
        self,
        parent_a: Sequence[SandAction],
        parent_b: Sequence[SandAction],
    ) -> tuple[list[SandAction], list[SandAction]]:
        length = min(len(parent_a), len(parent_b))
        if length < 2 or self.rng.random() > self.config.crossover_rate:
            return list(parent_a), list(parent_b)

        ctype = self.config.crossover_type.lower()
        if ctype == "single_point":
            pt = self.rng.randint(1, length - 1)
            child_a = list(parent_a[:pt]) + list(parent_b[pt:])
            child_b = list(parent_b[:pt]) + list(parent_a[pt:])
        elif ctype == "two_point":
            if length > 2:
                p1, p2 = sorted(self.rng.sample(range(1, length), 2))
            else:
                p1, p2 = 1, 1
            child_a = list(parent_a[:p1]) + list(parent_b[p1:p2]) + list(parent_a[p2:])
            child_b = list(parent_b[:p1]) + list(parent_a[p1:p2]) + list(parent_b[p2:])
        else:
            raise ValueError(f"Unknown crossover type: {ctype!r}")
        return child_a, child_b

    def crossover(
        self,
        parent_a: Sequence[SandAction],
        parent_b: Sequence[SandAction],
        initial_state: Optional[SandState] = None,
    ) -> tuple[list[SandAction], list[SandAction]]:
        """Step 6: Single-point or two-point crossover."""
        if initial_state is not None and self.config.lethal_mode == "resample":
            for _ in range(3):
                ca, cb = self._raw_crossover(parent_a, parent_b)
                if (not self.env.execute_sequence(initial_state, ca).is_lethal and
                        not self.env.execute_sequence(initial_state, cb).is_lethal):
                    return ca, cb
            ca, cb = self._raw_crossover(parent_a, parent_b)
            return (
                self._repair_sequence(initial_state, ca),
                self._repair_sequence(initial_state, cb),
            )

        ca, cb = self._raw_crossover(parent_a, parent_b)
        if initial_state is not None and self.config.lethal_mode == "repair":
            ca = self._repair_sequence(initial_state, ca)
            cb = self._repair_sequence(initial_state, cb)
        return ca, cb

    def _raw_mutate(self, sequence: Sequence[SandAction]) -> list[SandAction]:
        seq = list(sequence)
        n = len(seq)
        if n == 0:
            return seq
        mtype = self.config.mutation_type.lower()
        if mtype == "point":
            idx = self.rng.randrange(n)
            alternatives = [a for a in self._all_actions if a != seq[idx]]
            if alternatives:
                seq[idx] = self.rng.choice(alternatives)
        elif mtype == "swap":
            if n >= 2:
                i, j = self.rng.sample(range(n), 2)
                seq[i], seq[j] = seq[j], seq[i]
        elif mtype == "reverse":
            if n >= 2:
                i, j = sorted(self.rng.sample(range(n), 2))
                seq[i:j + 1] = reversed(seq[i:j + 1])
        else:
            raise ValueError(f"Unknown mutation type: {mtype!r}")
        return seq

    def _repair_sequence(self, initial_state: SandState, sequence: Sequence[SandAction]) -> list[SandAction]:
        """Repair any illegal move along the trajectory while preserving length L."""
        state = initial_state
        repaired: list[SandAction] = []
        for action in sequence:
            if self.env.goal_test(state):
                repaired.append(action)
                continue
            legal = self.env.valid_actions(state)
            if not legal:
                repaired.append(action)
                continue
            chosen = action if action in legal else self.rng.choice(legal)
            repaired.append(chosen)
            state = self.env.result_fast(state, chosen)
        return repaired

    def mutate(
        self,
        sequence: Sequence[SandAction],
        initial_state: Optional[SandState] = None,
        force: bool = False,
    ) -> list[SandAction]:
        """Step 6: Apply stochastic mutation (``point``, ``swap``, or ``reverse``).

        Handles lethal mutations when ``initial_state`` is provided according to
        ``config.lethal_mode``:
        - ``"resample"``: reject lethal mutations and resample until valid (up to max retries).
        - ``"zero_fitness"``: retain the mutated sequence so ``fitness()`` scores it 0.0.
        - ``"repair"``: replace any invalid steps with random legal moves.
        """
        seq = list(sequence)
        if not seq or (not force and self.rng.random() > self.config.mutation_rate):
            return seq

        mode = self.config.lethal_mode
        if initial_state is None or mode == "zero_fitness":
            return self._raw_mutate(seq)

        if mode == "repair":
            return self._repair_sequence(initial_state, self._raw_mutate(seq))

        # mode == "resample"
        for _ in range(5):
            candidate = self._raw_mutate(seq)
            if not self.env.execute_sequence(initial_state, candidate).is_lethal:
                return candidate
        # Fallback: repair mutated sequence if random resamples hit illegal steps
        return self._repair_sequence(initial_state, self._raw_mutate(seq))

    # ---- Full Generational GA Loop ----

    def solve(self, initial_state: SandState) -> SearchResult:
        """Run Darwinian GA evolution, optimizing path cost via Large_constant - path_cost."""
        start = time.perf_counter()
        self.rng = random.Random(self.config.seed)
        metrics = SearchMetrics()

        if self.env.goal_test(initial_state):
            metrics.elapsed_ms = (time.perf_counter() - start) * 1000
            return SearchResult(self.name, self.category, "solved", True, initial_state, initial_state, [], 0, metrics)

        population = self.generate_population(initial_state)

        best_ever_fitness = float("-inf")
        best_ever_sequence: list[SandAction] = []
        best_ever_result: Optional[FitnessResult] = None
        history: list[dict] = []
        gens_since_improvement = 0
        first_solved_gen: Optional[int] = None
        total_lethal_seen = 0

        for gen in range(self.config.num_generations):
            evaluated = [self.fitness(initial_state, seq) for seq in population]
            metrics.nodes_expanded += len(evaluated)
            lethal_count = sum(1 for r in evaluated if r.evaluation.is_lethal)
            total_lethal_seen += lethal_count

            gen_scores = [r.fitness for r in evaluated]
            gen_best_idx = max(range(len(gen_scores)), key=lambda i: gen_scores[i])
            gen_best_fitness = gen_scores[gen_best_idx]
            gen_mean_fitness = sum(gen_scores) / len(gen_scores)
            gen_min_conflict = min(r.evaluation.min_conflict_along_path for r in evaluated)
            gen_best_eval = evaluated[gen_best_idx].evaluation

            if gen_best_fitness > best_ever_fitness:
                best_ever_fitness = gen_best_fitness
                best_ever_sequence = list(population[gen_best_idx])
                best_ever_result = evaluated[gen_best_idx]
                gens_since_improvement = 0
            else:
                gens_since_improvement += 1

            if first_solved_gen is None and best_ever_result is not None and best_ever_result.evaluation.solved:
                first_solved_gen = gen

            history.append({
                "generation": gen,
                "best_fitness": round(gen_best_fitness, 2),
                "mean_fitness": round(gen_mean_fitness, 2),
                "min_conflict": gen_min_conflict,
                "best_path_cost": gen_best_eval.path_cost,
                "best_solved": gen_best_eval.solved,
                "lethal_count": lethal_count,
            })

            # Once solved, allow stagnation_patience generations to minimize path_cost
            if (
                best_ever_result is not None
                and best_ever_result.evaluation.solved
                and gens_since_improvement >= self.config.stagnation_patience
            ):
                break

            elite_indices = sorted(
                range(len(gen_scores)), key=lambda i: gen_scores[i], reverse=True
            )[: self.config.elitism_count]
            elites = [list(population[i]) for i in elite_indices]

            mating_pool = self.select(initial_state, population, evaluated)
            pairs = self.pair_mating_pool(mating_pool)

            next_gen: list[list[SandAction]] = list(elites)
            for parent_a, parent_b in pairs:
                child_a, child_b = self.crossover(parent_a, parent_b, initial_state)
                child_a = self.mutate(child_a, initial_state)
                child_b = self.mutate(child_b, initial_state)
                next_gen.append(child_a)
                if len(next_gen) < self.config.population_size:
                    next_gen.append(child_b)

            population = next_gen[: self.config.population_size]

        metrics.elapsed_ms = (time.perf_counter() - start) * 1000
        metrics.extra["generations_run"] = len(history)
        metrics.extra["first_solved_gen"] = first_solved_gen
        metrics.extra["total_lethal_seen"] = total_lethal_seen
        metrics.extra["best_fitness"] = round(best_ever_fitness, 2)

        if best_ever_result is not None and best_ever_result.evaluation.solved:
            eval_detail = self.env.execute_sequence(
                initial_state, best_ever_sequence, record_trajectory=True
            )
            return SearchResult(
                algorithm=self.name,
                category=self.category,
                status="solved",
                solved=True,
                initial_state=initial_state,
                final_state=eval_detail.final_state,
                actions=list(eval_detail.executed_actions),
                path_cost=eval_detail.path_cost,
                metrics=metrics,
                heuristic_name=self.config.fitness_config.heuristic_name,
                history=history,
            )

        final_state = best_ever_result.evaluation.final_state if best_ever_result else initial_state
        path_cost = best_ever_result.evaluation.path_cost if best_ever_result else 0
        return SearchResult(
            algorithm=self.name,
            category=self.category,
            status="not_found",
            solved=False,
            initial_state=initial_state,
            final_state=final_state,
            actions=[],
            path_cost=path_cost,
            metrics=metrics,
            heuristic_name=self.config.fitness_config.heuristic_name,
            history=history,
        )
