"""Reproducible 100-instance evaluation, multi-algorithm benchmark, GA ablations, and figure generator."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))

from sandbox_puzzle import SandboxEnvironment, SandState
from sandbox_puzzle.heuristics import FitnessConfig
from sandbox_puzzle.solvers import (
    AStarSolver, BFSSolver, DFSSolver, GAConfig, GeneticAlgorithmSolver,
    GreedyBestFirstSolver, HillClimbingSolver, IDDFSSolver, LocalBeamSolver,
    RBFSSolver, SimulatedAnnealingSolver, UCSSolver, WeightedAStarSolver,
)


def effective_branching_factor(
    nodes_expanded: int, depth: int, tol: float = 1e-9, max_iter: int = 100
) -> float:
    """Solve N + 1 = 1 + b* + ... + (b*)^d for b* >= 1.0 using bisection."""
    if depth <= 0:
        return 0.0
    if nodes_expanded <= depth:
        return 1.0
    target = float(nodes_expanded + 1)

    def poly_sum(b: float) -> float:
        if abs(b - 1.0) < 1e-12:
            return float(depth + 1)
        total = 1.0
        term = 1.0
        for _ in range(depth):
            term *= b
            total += term
        return total

    low, high = 1.0, max(2.0, float(nodes_expanded) ** (1.0 / depth) + 1.0)
    while poly_sum(high) < target:
        high *= 2.0
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        val = poly_sum(mid)
        if abs(val - target) <= tol or (high - low) <= tol:
            return round(mid, 6)
        if val < target:
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high), 6)


def run_100_instance_evaluation(env: SandboxEnvironment, states: list[SandState]) -> dict[str, Any]:
    """Run A*/UCS optimal baseline + GA on 100 distinct random initial Sandbox states."""
    results: list[dict[str, Any]] = []
    for i, state in enumerate(states):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [100-Instance Eval] Processing {i + 1}/{len(states)}...", flush=True)
        opt = AStarSolver(env, heuristic="network_bound", max_nodes=300_000, max_time_ms=10_000.0).solve(state)
        if not opt.solved:
            opt = UCSSolver(env, max_nodes=300_000, max_time_ms=6_000.0).solve(state)
        opt_cost = opt.path_cost if opt.solved else None

        ga = GeneticAlgorithmSolver(
            env,
            config=GAConfig(
                population_size=60,
                sequence_length=26,
                num_generations=90,
                selection_method="tournament",
                tournament_k=4,
                crossover_type="two_point",
                mutation_type="point",
                mutation_rate=0.25,
                lethal_mode="resample",
                stagnation_patience=20,
                seed=42 + i,
                fitness_config=FitnessConfig(heuristic_name="network_bound"),
            ),
        )
        ga_res = ga.solve(state)

        record: dict[str, Any] = {
            "instance": i + 1,
            "boxes": list(state.boxes),
            "total_sand": state.total_sand,
            "optimal_solved": opt.solved,
            "optimal_cost": opt_cost,
            "optimal_moves": len(opt.actions) if opt.solved else None,
            "optimal_nodes": opt.metrics.nodes_expanded,
            "ga_solved": ga_res.solved,
            "ga_cost": ga_res.path_cost,
            "ga_moves": len(ga_res.actions) if ga_res.solved else 0,
            "ga_nodes": ga_res.metrics.nodes_expanded,
            "ga_elapsed_ms": round(ga_res.metrics.elapsed_ms, 2),
            "ga_first_solved_gen": ga_res.metrics.extra.get("first_solved_gen"),
        }
        if opt_cost and opt_cost > 0:
            record["ga_opt_ratio_all"] = round(ga_res.path_cost / opt_cost, 4)
            record["ga_opt_ratio"] = round(ga_res.path_cost / opt_cost, 4) if ga_res.solved else None
            record["ga_is_optimal"] = (ga_res.path_cost == opt_cost) if ga_res.solved else False
        results.append(record)

    ga_successes = [r for r in results if r["ga_solved"]]
    ga_optimal_count = sum(1 for r in ga_successes if r.get("ga_is_optimal", False))
    ratios_all = [r["ga_opt_ratio_all"] for r in results if r.get("ga_opt_ratio_all") is not None]
    ratios_solved = [r["ga_opt_ratio"] for r in ga_successes if r.get("ga_opt_ratio") is not None]

    summary = {
        "total_instances": len(results),
        "optimal_baseline_solved": sum(1 for r in results if r["optimal_solved"]),
        "ga_success_count": len(ga_successes),
        "ga_success_rate_pct": round(100.0 * len(ga_successes) / max(1, len(results)), 2),
        "ga_optimal_among_successes_count": ga_optimal_count,
        "ga_optimal_among_successes_pct": round(100.0 * ga_optimal_count / max(1, len(ga_successes)), 2),
        "mean_ratio_all_100": round(statistics.mean(ratios_all), 4) if ratios_all else None,
        "median_ratio_all_100": round(statistics.median(ratios_all), 4) if ratios_all else None,
        "mean_ratio_solved_only": round(statistics.mean(ratios_solved), 4) if ratios_solved else None,
        "median_ratio_solved_only": round(statistics.median(ratios_solved), 4) if ratios_solved else None,
        "mean_optimal_cost": round(statistics.mean(r["optimal_cost"] for r in results if r["optimal_cost"]), 2),
        "mean_ga_cost_solved": round(statistics.mean(r["ga_cost"] for r in ga_successes), 2) if ga_successes else None,
        "unsolved_cost_convention": "Executed valid-prefix step_cost sum of best chromosome (recorded even when goal not reached).",
    }
    return {"instances": results, "summary": summary}


def run_multi_algorithm_comparison(env: SandboxEnvironment, states: list[SandState]) -> list[dict[str, Any]]:
    """Compare all 4 search families across a 25-instance subset."""
    subset = states[:25]
    specs = [
        ("BFS", lambda s, i: BFSSolver(env, max_nodes=35_000, max_time_ms=1500)),
        ("UCS", lambda s, i: UCSSolver(env, max_nodes=35_000, max_time_ms=1500)),
        ("DFS", lambda s, i: DFSSolver(env, max_nodes=35_000, max_time_ms=1500)),
        ("IDDFS", lambda s, i: IDDFSSolver(env, max_depth=22, max_nodes=40_000, max_time_ms=1500)),
        ("Greedy (network_bound)", lambda s, i: GreedyBestFirstSolver(env, heuristic="network_bound", max_nodes=35_000, max_time_ms=1500)),
        ("A* (cut_bound)", lambda s, i: AStarSolver(env, heuristic="cut_bound", max_nodes=60_000, max_time_ms=3000)),
        ("A* (network_bound)", lambda s, i: AStarSolver(env, heuristic="network_bound", max_nodes=60_000, max_time_ms=3000)),
        ("RBFS (network_bound)", lambda s, i: RBFSSolver(env, heuristic="network_bound", max_nodes=60_000, max_time_ms=3000)),
        ("Weighted A* (w=1.5)", lambda s, i: WeightedAStarSolver(env, heuristic="network_bound", weight=1.5, max_nodes=60_000, max_time_ms=3000)),
        ("HC (Steepest)", lambda s, i: HillClimbingSolver(env, variant="steepest", heuristic="network_bound", seed=42 + i)),
        ("Simulated Annealing", lambda s, i: SimulatedAnnealingSolver(env, heuristic="network_bound", max_iterations=1500, seed=42 + i)),
        ("Local Beam (k=16)", lambda s, i: LocalBeamSolver(env, heuristic="network_bound", beam_width=16, max_steps=120)),
        ("Genetic Algorithm", lambda s, i: GeneticAlgorithmSolver(env, GAConfig(population_size=80, sequence_length=28, num_generations=100, seed=42 + i))),
    ]

    summary_rows: list[dict[str, Any]] = []
    for label, factory in specs:
        solved_cnt = 0
        costs = []
        nodes_all = []
        nodes_solved = []
        times = []
        b_stars = []
        cat = ""
        for i, st in enumerate(subset):
            res = factory(st, i).solve(st)
            cat = res.category
            nodes_all.append(res.metrics.nodes_expanded)
            times.append(res.metrics.elapsed_ms)
            if res.solved:
                solved_cnt += 1
                costs.append(res.path_cost)
                nodes_solved.append(res.metrics.nodes_expanded)
                if len(res.actions) > 0:
                    b_stars.append(effective_branching_factor(res.metrics.nodes_expanded, len(res.actions)))

        summary_rows.append({
            "algorithm": label,
            "category": cat,
            "solved": solved_cnt,
            "total": len(subset),
            "solve_rate_pct": round(100.0 * solved_cnt / len(subset), 1),
            "mean_cost_solved": round(statistics.mean(costs), 2) if costs else None,
            "mean_nodes_all": round(statistics.mean(nodes_all), 1),
            "mean_nodes_solved": round(statistics.mean(nodes_solved), 1) if nodes_solved else None,
            "mean_time_ms": round(statistics.mean(times), 2),
            "mean_b_star": round(statistics.mean(b_stars), 4) if b_stars else None,
        })
    return summary_rows


def run_ga_ablation(env: SandboxEnvironment, states: list[SandState]) -> dict[str, Any]:
    """Run GA ablation experiments: Large_constant sensitivity + operator & lethal-mode comparison."""
    ablation_states = states[:15]

    lc_values = [200, 1000, 10000, 50000]
    lc_results = []
    for lc in lc_values:
        solved = 0
        costs = []
        for i, state in enumerate(ablation_states):
            ga = GeneticAlgorithmSolver(
                env,
                config=GAConfig(
                    population_size=60, sequence_length=26, num_generations=70,
                    fitness_config=FitnessConfig(large_constant=float(lc), base_constant=2000.0),
                    seed=42 + i,
                ),
            )
            res = ga.solve(state)
            if res.solved:
                solved += 1
                costs.append(res.path_cost)
        lc_results.append({
            "large_constant": lc,
            "solved": solved,
            "total": len(ablation_states),
            "solve_rate_pct": round(100.0 * solved / len(ablation_states), 1),
            "mean_cost": round(statistics.mean(costs), 2) if costs else None,
        })

    configs = [
        ("4-Tourn + 2-Pt + Point (Resample)", "tournament", "two_point", "point", "resample"),
        ("4-Tourn + 1-Pt + Point (Resample)", "tournament", "single_point", "point", "resample"),
        ("Roulette + 2-Pt + Point (Resample)", "roulette", "two_point", "point", "resample"),
        ("4-Tourn + 2-Pt + Swap (Resample)", "tournament", "two_point", "swap", "resample"),
        ("4-Tourn + 2-Pt + Reverse (Resample)", "tournament", "two_point", "reverse", "resample"),
        ("4-Tourn + 2-Pt + Point (ZeroFit)", "tournament", "two_point", "point", "zero_fitness"),
        ("4-Tourn + 2-Pt + Point (Repair)", "tournament", "two_point", "point", "repair"),
    ]
    operator_results = []
    histories: dict[str, list[list[dict[str, Any]]]] = {}
    for label, sel, xo, mut, lethal in configs:
        print(f"  [Ablation] {label}...", flush=True)
        solved = 0
        costs = []
        histories[label] = []
        for i, state in enumerate(ablation_states):
            ga = GeneticAlgorithmSolver(
                env,
                config=GAConfig(
                    population_size=60, sequence_length=26, num_generations=70,
                    selection_method=sel, crossover_type=xo, mutation_type=mut,
                    lethal_mode=lethal, seed=42 + i,
                ),
            )
            res = ga.solve(state)
            histories[label].append(res.history)
            if res.solved:
                solved += 1
                costs.append(res.path_cost)
        operator_results.append({
            "config": label,
            "solved": solved,
            "total": len(ablation_states),
            "solve_rate_pct": round(100.0 * solved / len(ablation_states), 1),
            "mean_cost": round(statistics.mean(costs), 2) if costs else None,
        })

    # Compute mean convergence curve for top 4 configs (generations 0..60)
    convergence_curves: dict[str, list[dict[str, float]]] = {}
    for label in [c[0] for c in configs[:5]]:
        runs = histories[label]
        curve = []
        for g in range(60):
            vals_fit = [r[min(g, len(r) - 1)]["best_fitness"] for r in runs if r]
            vals_conf = [r[min(g, len(r) - 1)]["min_conflict"] for r in runs if r]
            if vals_fit:
                curve.append({
                    "generation": g,
                    "mean_best_fitness": round(statistics.mean(vals_fit), 2),
                    "mean_min_conflict": round(statistics.mean(vals_conf), 2),
                })
        convergence_curves[label] = curve

    return {
        "large_constant_sensitivity": lc_results,
        "operator_ablation": operator_results,
        "convergence_curves": convergence_curves,
    }


def generate_figures(
    eval_data: dict[str, Any],
    multi_algo: list[dict[str, Any]],
    ablation_data: dict[str, Any],
    figures_dir: Path,
) -> None:
    """Generate 4 publication-ready Matplotlib figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    figures_dir.mkdir(parents=True, exist_ok=True)
    instances = eval_data["instances"]
    summary = eval_data["summary"]

    # Fig 1: GA vs Optimal 100-problem scatter & summary bars
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=180)
    solved_inst = [r for r in instances if r["ga_solved"] and r["optimal_solved"]]
    unsolved_inst = [r for r in instances if not r["ga_solved"] and r["optimal_solved"]]

    ax = axes[0]
    if solved_inst:
        ax.scatter(
            [r["optimal_cost"] for r in solved_inst],
            [r["ga_cost"] for r in solved_inst],
            c="#059669", alpha=0.75, label=f"GA Solved ({len(solved_inst)}/100)", s=42, edgecolors="#064e3b", linewidths=0.5
        )
    if unsolved_inst:
        ax.scatter(
            [r["optimal_cost"] for r in unsolved_inst],
            [r["ga_cost"] for r in unsolved_inst],
            c="#dc2626", alpha=0.8, marker="x", label=f"GA Unsolved ({len(unsolved_inst)}/100)", s=48
        )
    max_val = max((max(r["optimal_cost"] or 0, r["ga_cost"] or 0) for r in instances), default=50)
    ax.plot([0, max_val * 1.05], [0, max_val * 1.05], "k--", alpha=0.4, label="Optimal Cost Line (y = x)")
    ax.set_xlabel("Exact Optimal Path Cost (A* / UCS)", fontsize=11)
    ax.set_ylabel("GA Path Cost", fontsize=11)
    ax.set_title("GA vs. Exact Optimal Cost Across 100 Random Boards", fontsize=12, fontweight="bold")
    ax.legend()

    ax = axes[1]
    labels = ["GA Goal\nSuccess Rate", "Exact Optimal\n(Among Solved)"]
    values = [summary["ga_success_rate_pct"], summary["ga_optimal_among_successes_pct"]]
    bars = ax.bar(labels, values, color=["#059669", "#2563eb"], width=0.48, edgecolor="#0f172a")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{val:.1f}%", ha="center", fontweight="bold", fontsize=11)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_title("100-Instance GA Success & Optimality", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig1_ga_vs_optimal_100.png")
    plt.close()

    # Fig 2: GA/Optimal ratio histogram (solved vs all 100)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=180)
    ratios_solved = [r["ga_opt_ratio"] for r in instances if r.get("ga_opt_ratio") is not None]
    if ratios_solved:
        ax.hist(ratios_solved, bins=14, color="#2563eb", edgecolor="#1e3a8a", alpha=0.82, label="Solved Instances")
        m_s = summary["mean_ratio_solved_only"]
        m_a = summary["mean_ratio_all_100"]
        ax.axvline(m_s, color="#059669", linestyle="--", linewidth=2.2, label=f"Mean (Solved Only): {m_s:.4f}")
        ax.axvline(m_a, color="#dc2626", linestyle=":", linewidth=2.2, label=f"Mean (All 100): {m_a:.4f}")
    ax.set_xlabel("GA_Path_cost / optimum_path_cost", fontsize=11)
    ax.set_ylabel("Instance Count", fontsize=11)
    ax.set_title("Distribution of GA / Optimal Path Cost Ratio (100 Random Sandbox States)", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "fig2_ga_opt_ratio_histogram.png")
    plt.close()

    # Fig 3: GA Convergence & Ablations
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=180)
    curves = ablation_data.get("convergence_curves", {})
    palette = ["#2563eb", "#059669", "#9333ea", "#d97706", "#dc2626"]
    for idx, (label, pts) in enumerate(curves.items()):
        axes[0].plot([p["generation"] for p in pts], [p["mean_min_conflict"] for p in pts],
                     label=label.replace(" (Resample)", ""), color=palette[idx % len(palette)], linewidth=2)
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Mean Min Conflict")
    axes[0].set_title("GA Convergence (Min Conflict)")
    axes[0].legend(fontsize=7.5)

    lc_data = ablation_data.get("large_constant_sensitivity", [])
    if lc_data:
        axes[1].bar([str(d["large_constant"]) for d in lc_data],
                    [d["solve_rate_pct"] for d in lc_data], color="#9333ea", edgecolor="#3b0764", alpha=0.85)
        axes[1].set_ylim(0, 110)
        axes[1].set_xlabel("Large_constant")
        axes[1].set_ylabel("Solve Rate (%)")
        axes[1].set_title("Large_constant Sensitivity")

    op_data = ablation_data.get("operator_ablation", [])
    if op_data:
        axes[2].barh([d["config"] for d in op_data], [d["solve_rate_pct"] for d in op_data],
                     color="#d97706", edgecolor="#78350f", alpha=0.85)
        axes[2].set_xlim(0, 110)
        axes[2].set_xlabel("Solve Rate (%)")
        axes[2].set_title("Operator & Lethal Mode Ablation")
    plt.tight_layout()
    plt.savefig(figures_dir / "fig3_ga_convergence_and_ablation.png")
    plt.close()

    # Fig 4: Multi-Algorithm Comparison
    if multi_algo:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
        cat_colors = {"uninformed": "#2563eb", "informed": "#059669", "local": "#d97706", "evolutionary": "#9333ea"}
        algos = [r["algorithm"] for r in multi_algo]
        rates = [r["solve_rate_pct"] for r in multi_algo]
        nodes = [r["mean_nodes_all"] for r in multi_algo]
        cols = [cat_colors.get(r["category"], "#64748b") for r in multi_algo]

        axes[0].barh(algos, rates, color=cols, alpha=0.88)
        axes[0].set_xlim(0, 110)
        axes[0].set_xlabel("Solve Rate (%)")
        axes[0].set_title("Solve Rate Across All 4 AI Search Families (25 Instances)")
        axes[0].invert_yaxis()

        axes[1].barh(algos, nodes, color=cols, alpha=0.88)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Mean Nodes / Evaluations (log scale)")
        axes[1].set_title("Search Effort Comparison (Lower is Faster)")
        axes[1].invert_yaxis()

        plt.tight_layout()
        plt.savefig(figures_dir / "fig4_multi_algorithm_comparison.png")
        plt.close()

    print(f"  Saved 4 figures to {figures_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="100-Instance Sandbox Puzzle Evaluation")
    parser.add_argument("--instances", type=int, default=100)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--json-out", default="../reports/evaluation_results.json")
    parser.add_argument("--figures-dir", default="../reports/figures")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    env = SandboxEnvironment(rows=args.rows)
    print(f"Generating {args.instances} distinct random valid initial states (rows={args.rows})...")
    states = env.generate_random_states(count=args.instances, base_seed=42)

    print("\n--- Running 100-Instance GA vs. A*/UCS Evaluation ---")
    eval_data = run_100_instance_evaluation(env, states)
    summary = eval_data["summary"]
    print(json.dumps(summary, indent=2))

    print("\n--- Running Multi-Algorithm Comparison (25 Instances) ---")
    multi_algo = run_multi_algorithm_comparison(env, states)

    ablation_data: dict[str, Any] = {}
    if not args.skip_ablation:
        print("\n--- Running GA Ablation Experiments (20 Instances) ---")
        ablation_data = run_ga_ablation(env, states)

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {"evaluation": eval_data, "multi_algorithm": multi_algo, "ablation": ablation_data},
            f,
            indent=2,
        )
    print(f"\nSaved full dataset to {out_path}")

    print("\n--- Generating Publication Figures ---")
    generate_figures(eval_data, multi_algo, ablation_data, Path(args.figures_dir))


if __name__ == "__main__":
    main()
