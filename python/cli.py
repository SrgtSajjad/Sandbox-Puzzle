"""Interactive CLI for the Sandbox Puzzle."""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from sandbox_puzzle import SandboxEnvironment, SandState
from sandbox_puzzle.heuristics import conflict_number
from sandbox_puzzle.solvers import (
    AStarSolver, BFSSolver, DFSSolver, DLSSolver, GAConfig,
    GeneticAlgorithmSolver, GreedyBestFirstSolver, HillClimbingSolver,
    IDDFSSolver, LocalBeamSolver, RBFSSolver, SimulatedAnnealingSolver,
    UCSSolver, WeightedAStarSolver,
)


def main():
    parser = argparse.ArgumentParser(description="Sandbox Puzzle CLI")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--preset", choices=["easy", "medium", "hard", "classic_funnel"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--algorithm", default="astar",
                        choices=["bfs", "ucs", "dfs", "dls", "iddfs",
                                 "greedy", "astar", "rbfs", "wastar",
                                 "hc_steepest", "hc_stochastic", "hc_restart",
                                 "sa", "beam", "ga"])
    parser.add_argument("--heuristic", default="network_bound", choices=["cut_bound", "network_bound"])
    parser.add_argument("--trace", action="store_true")
    # GA params
    parser.add_argument("--pop-size", type=int, default=80)
    parser.add_argument("--seq-len", type=int, default=28)
    parser.add_argument("--generations", type=int, default=120)
    parser.add_argument("--ga-selection", default="tournament", choices=["tournament", "roulette"])
    parser.add_argument("--ga-crossover", default="two_point", choices=["single_point", "two_point"])
    parser.add_argument("--ga-mutation", default="point", choices=["point", "swap", "reverse"])
    parser.add_argument("--ga-lethal", default="resample", choices=["resample", "zero_fitness", "repair"])

    args = parser.parse_args()
    env = SandboxEnvironment(rows=args.rows)

    if args.preset:
        state = env.get_preset(args.preset)
    else:
        state = env.generate_random_state(seed=args.seed)

    print(f"=== Sandbox Puzzle ({args.rows} rows) ===")
    print(f"Initial state: {state}")
    print(f"Total sand: {state.total_sand} half-units")
    print(f"Conflict number: {conflict_number(state)}")
    print(f"Algorithm: {args.algorithm}")
    print()

    algo = args.algorithm
    if algo == "bfs":
        solver = BFSSolver(env)
    elif algo == "ucs":
        solver = UCSSolver(env)
    elif algo == "dfs":
        solver = DFSSolver(env)
    elif algo == "dls":
        solver = DLSSolver(env)
    elif algo == "iddfs":
        solver = IDDFSSolver(env)
    elif algo == "greedy":
        solver = GreedyBestFirstSolver(env, heuristic=args.heuristic)
    elif algo == "astar":
        solver = AStarSolver(env, heuristic=args.heuristic)
    elif algo == "rbfs":
        solver = RBFSSolver(env, heuristic=args.heuristic)
    elif algo == "wastar":
        solver = WeightedAStarSolver(env, heuristic=args.heuristic, weight=1.5)
    elif algo == "hc_steepest":
        solver = HillClimbingSolver(env, variant="steepest", heuristic=args.heuristic, seed=args.seed)
    elif algo == "hc_stochastic":
        solver = HillClimbingSolver(env, variant="stochastic", heuristic=args.heuristic, seed=args.seed)
    elif algo == "hc_restart":
        solver = HillClimbingSolver(env, variant="random_restart", heuristic=args.heuristic, seed=args.seed)
    elif algo == "sa":
        solver = SimulatedAnnealingSolver(env, heuristic=args.heuristic, seed=args.seed)
    elif algo == "beam":
        solver = LocalBeamSolver(env, heuristic=args.heuristic)
    elif algo == "ga":
        from sandbox_puzzle.heuristics import FitnessConfig
        ga_cfg = GAConfig(
            population_size=args.pop_size,
            sequence_length=args.seq_len,
            num_generations=args.generations,
            selection_method=args.ga_selection,
            crossover_type=args.ga_crossover,
            mutation_type=args.ga_mutation,
            lethal_mode=args.ga_lethal,
            seed=args.seed,
            fitness_config=FitnessConfig(heuristic_name=args.heuristic),
        )
        solver = GeneticAlgorithmSolver(env, config=ga_cfg)
    else:
        print(f"Unknown algorithm: {algo}")
        sys.exit(1)

    result = solver.solve(state)

    print(f"Status: {result.status}")
    print(f"Solved: {result.solved}")
    print(f"Path cost: {result.path_cost}")
    print(f"Actions: {len(result.actions)}")
    print(f"Nodes expanded: {result.metrics.nodes_expanded}")
    print(f"Nodes generated: {result.metrics.nodes_generated}")
    print(f"Elapsed: {result.metrics.elapsed_ms:.1f} ms")

    if args.trace and result.actions:
        print("\n--- Solution Trace ---")
        s = state
        for i, action in enumerate(result.actions):
            after = env.result(s, action)
            cost = env.step_cost(s, action, after)
            print(f"  Step {i+1}: {action.describe(env.rows)} [cost={cost}]")
            s = after
        print(f"  Final state: {s}")
        print(f"  Goal reached: {env.goal_test(s)}")

    if result.history:
        print(f"\n--- GA Convergence (last 5 generations) ---")
        for entry in result.history[-5:]:
            print(f"  Gen {entry['generation']:3d}: best_fitness={entry['best_fitness']:.1f}  "
                  f"mean={entry['mean_fitness']:.1f}  min_conflict={entry['min_conflict']}  "
                  f"solved={entry['best_solved']}")


if __name__ == "__main__":
    main()
