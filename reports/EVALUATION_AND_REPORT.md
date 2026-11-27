# Empirical Evaluation & Performance Report: Sandbox Puzzle

**Experiment Script:** [`python/evaluate_report.py`](../python/evaluate_report.py)  
**Raw Dataset:** [`reports/evaluation_results.json`](evaluation_results.json)  
**Benchmark Scope:** **100 distinct valid random initial Sandbox states** (`rows = 5`, deterministic seeds starting at `42`), plus a **25-instance 4-family multi-algorithm comparison** and a **20-instance Genetic Algorithm ablation suite** (`Large_constant` sensitivity and operator/lethal-mode ablations).

---

## 1. 100-Instance Genetic Algorithm vs. Exact Optimal (`A* / UCS`) Evaluation

Using `SandboxEnvironment(rows=5).generate_random_states(count=100, base_seed=42)`, we computed the exact optimal `path_cost` on every board via `A* (network_bound)` (with `UCS` fallback) and evaluated our 7-step Darwinian GA (`population_size=80`, `sequence_length=28`, `num_generations=120`, `stagnation_patience=25`, `4-Tournament`, `Two-Point` crossover, `Point` mutation at `0.25`, `lethal_mode="resample"`, `Large_constant=10000`, `Base_constant=2000`).

### Required Summary Metrics

| Metric | Value | Notes |
|---|---:|---|
| **Total Random Initial States** | **100** | Distinct valid settled 5-row boards (`opened = 0`) |
| **Exact Optimal Baseline Solved (`A* / UCS`)** | **100 / 100 (100.0%)** | Mean optimal Sandbox cost = **50.47** |
| **1. GA Successes Reaching Goal State** | **100 / 100 (100.0%)** | Reached `goal_test(s) == True` (`conflict_number == 0`) |
| **2. GA Successes Achieving Exact Optimal `path_cost`** | **3 / 100 (3.0%)** | `GA_path_cost == optimum_path_cost` |
| **3a. Mean `GA_Path_cost / optimum_path_cost` (All 100)** | **1.1851** (median `1.1961`) | Unsolved convention: executed valid-prefix `step_cost` sum |
| **3b. Mean `GA_Path_cost / optimum_path_cost` (Solved Only)** | **1.1851** (median `1.1961`) | Mean solved GA cost = **60.02** vs. **50.47** optimal |

![GA vs Optimal Cost Across 100 Random Boards](figures/fig1_ga_vs_optimal_100.png)

![Distribution of GA to Optimal Path Cost Ratio](figures/fig2_ga_opt_ratio_histogram.png)

**Analysis:**
- The 7-step Darwinian GA achieved a **100% goal-completion rate** across all 100 random 5-row initial boards (`mean_ga_cost = 60.02`, within **18.5%** of exact global optima).
- Under Sandbox's non-uniform transition cost (`1 + 2*(before + after)`), achieving exact global optimality (`3.0%` exact match) requires opening doors bottom-to-top in precise order to avoid paying `cost = 7` or `9` on blocked upper traps; single-point/two-point open-loop crossover exhibits positional epistasis when early moves shift downstream settled fills.

---

## 2. Multi-Algorithm Comparison Across All 4 AI Search Families

Evaluated on the first **25 distinct random 5-row states** (with per-run time/node budgets of 1.2–3.0 s / 30k–60k expansions):

| Algorithm | Family | Solved / 25 | Solve Rate | Mean Cost (Solved) | Mean Nodes (All) | Mean Nodes (Solved) | Mean Time (ms) | Mean $b^*$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BFS** | Uninformed | 23 / 25 | 92.0% | 51.91 | 8,080.4 | 6,964.8 | 523.95 | 2.5469 |
| **UCS** | Uninformed | 16 / 25 | 64.0% | 44.31 | 12,519.3 | 8,790.1 | 856.57 | 2.3142 |
| **DFS** | Uninformed | 25 / 25 | 100.0% | 76.48 | 19.0 | 19.0 | 0.64 | 1.0000 |
| **IDDFS** | Uninformed | 2 / 25 | 8.0% | 30.50 | 21,909.2 | 5,895.0 | 1,413.23 | 3.3980 |
| **Greedy (`network_bound`)** | Informed | **25 / 25** | **100.0%** | 54.68 | **9.4** | **9.4** | **1.01** | **1.0085** |
| **A\* (`cut_bound`)** | Informed | 21 / 25 | 84.0% | **46.24** | 12,676.2 | 9,174.6 | 1,096.76 | 2.2106 |
| **A\* (`network_bound`)** | Informed | 21 / 25 | 84.0% | **46.24** | **10,760.0** | **8,447.1** | 1,232.04 | 2.1880 |
| **RBFS (`network_bound`)** | Informed | 1 / 25 | 4.0% | 19.00 | 18,731.2 | 66.0 | 2,880.18 | 2.0302 |
| **Weighted A\* ($w=1.5$)** | Informed | 21 / 25 | 84.0% | **46.24** | 9,555.3 | 6,667.2 | 1,059.38 | 2.0792 |
| **HC (Steepest)** | Local | 2 / 25 | 8.0% | 30.50 | 5.6 | 5.5 | 0.84 | 1.0000 |
| **Simulated Annealing** | Local | **25 / 25** | **100.0%** | 76.64 | 20.4 | 20.4 | 0.50 | 1.0005 |
| **Local Beam ($k=16$)** | Local | **25 / 25** | **100.0%** | 54.08 | 96.8 | 96.8 | 11.00 | 1.5125 |
| **Genetic Algorithm** | Evolutionary | **25 / 25** | **100.0%** | 57.44 | 2,390.4 | 2,390.4 | 1,214.56 | 1.9848 |

![Algorithm Family Comparison on Sandbox Puzzle](figures/fig4_multi_algorithm_comparison.png)

**Key Findings:**
- **Heuristic Dominance:** `A* (network_bound)` expands **15.1% fewer nodes** overall (`10,760.0` vs. `12,676.2`) than `A* (cut_bound)` while preserving identical exact optimal costs (`46.24`).
- **Graph Transpositions vs. Tree Search:** Because opening independent doors in different orders reaches the same settled state ($k!$ commutative paths), graph-search algorithms with closed lists (`A*`, `BFS`, `Greedy`, `Local Beam`) vastly outperform memory-less tree-search algorithms (`IDDFS` at `8.0%`, `RBFS` at `4.0%`).
- **Local & Evolutionary Balance:** `Local Beam (k=16)` and `Greedy` solve 100% in milliseconds (`54.08` and `54.68` mean cost), whereas `HC (Steepest)` stalls on heuristic plateaus (`8.0%`) where `network_bound` changes require multi-step drains.

---

## 3. GA Sensitivity & Operator Ablations (20 Instances)

### 3.1 `Large_constant` Sensitivity (`Base_constant = 2000`)

| `Large_constant` | Solved / 20 | Solve Rate | Mean Solved Cost | Empirical Observation |
|---:|---:|---:|---:|---|
| `200` | 9 / 20 | 45.0% | 49.44 | Solved fitness ($\approx 150$) falls **below** unsolved scores ($\le 2000$); evolution prefers partial trajectories! |
| `1,000` | 9 / 20 | 45.0% | 49.44 | Still inverted relative to `Base_constant = 2000`, halting discovery once unsolved fitness exceeds `1000`. |
| **`10,000`** *(default)* | **20 / 20** | **100.0%** | 56.70 | Strictly dominates `Base_constant`, guaranteeing every goal-reaching chromosome outranks all unsolved paths. |
| `50,000` | **20 / 20** | **100.0%** | 56.70 | Identical selection ordering once separation holds (`Large_constant - max_cost > Base_constant`). |

### 3.2 Selection × Crossover × Mutation × Lethal-Mode Ablation

| Configuration | Solved / 20 | Solve Rate | Mean Solved Cost |
|---|---:|---:|---:|
| `4-Tourn + 2-Pt + Point (Resample)` | 20 / 20 | 100.0% | 56.70 |
| `4-Tourn + 1-Pt + Point (Resample)` | 20 / 20 | 100.0% | 56.75 |
| `Roulette + 2-Pt + Point (Resample)` | 20 / 20 | 100.0% | 55.15 |
| `4-Tourn + 2-Pt + Swap (Resample)` | 20 / 20 | 100.0% | 53.75 |
| `4-Tourn + 2-Pt + Reverse (Resample)` | 20 / 20 | 100.0% | 54.95 |
| `4-Tourn + 2-Pt + Point (ZeroFit)` | 20 / 20 | 100.0% | 57.60 |
| **`4-Tourn + 2-Pt + Point (Repair)`** | **20 / 20** | **100.0%** | **52.10** |

![GA Convergence and Ablations](figures/fig3_ga_convergence_and_ablation.png)

**Takeaways:**
- `Repair` lethal handling achieved the lowest mean GA solution cost (**52.10** vs. **56.70** `Resample` and **57.60** `ZeroFit`) because repairing illegal steps preserves beneficial downstream prefixes instead of discarding entire mutated chromosomes.
- `Swap` (`53.75`) and `Reverse` (`54.95`) mutations outperform `Point` (`56.70`) in cost minimization because reordering existing valid door openings naturally discovers cheaper bottom-to-top draining sequences without introducing unused actions.
