"""Multi-seed JSON/CSV benchmark runner across all four search families."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))

from sandbox_puzzle import SandboxEnvironment
from sandbox_puzzle.heuristics import FitnessConfig
from sandbox_puzzle.solvers import (
    AStarSolver, BFSSolver, DFSSolver, DLSSolver, GAConfig,
    GeneticAlgorithmSolver, GreedyBestFirstSolver, HillClimbingSolver,
    IDDFSSolver, LocalBeamSolver, RBFSSolver, SimulatedAnnealingSolver,
    UCSSolver, WeightedAStarSolver,
)


def run_benchmark(rows: int = 5, seeds: list[int] | None = None) -> list[dict[str, Any]]:
    env = SandboxEnvironment(rows=rows)
    test_seeds = seeds or [11, 22, 33, 44, 55, 66, 77, 88, 99, 111]
    records: list[dict[str, Any]] = []

    for seed in test_seeds:
        state = env.generate_random_state(seed=seed)
        solvers = [
            BFSSolver(env, max_nodes=40_000, max_time_ms=2000),
            UCSSolver(env, max_nodes=40_000, max_time_ms=2000),
            DFSSolver(env, max_nodes=40_000, max_time_ms=2000),
            IDDFSSolver(env, max_depth=25, max_nodes=50_000, max_time_ms=2000),
            GreedyBestFirstSolver(env, heuristic="network_bound", max_nodes=40_000, max_time_ms=2000),
            AStarSolver(env, heuristic="cut_bound", max_nodes=60_000, max_time_ms=3000),
            AStarSolver(env, heuristic="network_bound", max_nodes=60_000, max_time_ms=3000),
            RBFSSolver(env, heuristic="network_bound", max_nodes=60_000, max_time_ms=3000),
            WeightedAStarSolver(env, heuristic="network_bound", weight=1.5, max_nodes=60_000, max_time_ms=3000),
            HillClimbingSolver(env, variant="steepest", heuristic="network_bound", seed=seed),
            SimulatedAnnealingSolver(env, heuristic="network_bound", seed=seed),
            LocalBeamSolver(env, heuristic="network_bound", beam_width=16),
            GeneticAlgorithmSolver(
                env,
                GAConfig(
                    population_size=80, sequence_length=28, num_generations=100,
                    seed=seed, fitness_config=FitnessConfig(heuristic_name="network_bound"),
                ),
            ),
        ]
        for solver in solvers:
            res = solver.solve(state)
            algo_label = res.algorithm
            if res.heuristic_name and res.algorithm == "A*":
                algo_label = f"A* ({res.heuristic_name})"
            records.append({
                "seed": seed,
                "boxes": list(state.boxes),
                "total_sand": state.total_sand,
                "algorithm": algo_label,
                "category": res.category,
                "solved": res.solved,
                "status": res.status,
                "path_cost": res.path_cost,
                "moves": len(res.actions),
                "nodes_expanded": res.metrics.nodes_expanded,
                "nodes_generated": res.metrics.nodes_generated,
                "elapsed_ms": round(res.metrics.elapsed_ms, 3),
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all Sandbox Puzzle solvers")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--json-out", default="../reports/benchmark_summary.json")
    parser.add_argument("--csv-out", default="../reports/benchmark_summary.csv")
    args = parser.parse_args()

    records = run_benchmark(rows=args.rows)
    json_path = Path(args.json_out)
    csv_path = Path(args.csv_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w") as f:
        json.dump(records, f, indent=2)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} benchmark records to {json_path} and {csv_path}.")


if __name__ == "__main__":
    main()
