# Two-Column Sand-Door Puzzle (Sandbox Puzzle) — University AI Course Project

An academic-grade OOP Python engine, zero-dependency static **2D / 3D** interactive web studio, 100-instance empirical evaluation suite, and formal mathematical documentation for the **Two-Column Sand-Door Puzzle** across all four classic AI Search paradigms (**Uninformed**, **Informed**, **Local Search**) and a **7-Step Darwinian Genetic Algorithm**.

**Live Web Demo (GitHub Pages):** [https://srgtsajjad.github.io/Sandbox-Puzzle/](https://srgtsajjad.github.io/Sandbox-Puzzle/)

---

## Course Deliverables & GA Steps Index

| Deliverable / Step | Description | Repository Path |
|---|---|---|
| **Deliverable 1 & Step 1** | OOP `SandState`, `SandAction`, `SandboxEnvironment` (settling physics, non-uniform cost, random state generator) | [`python/sandbox_puzzle/`](python/sandbox_puzzle/) & [`docs/js/core/`](docs/js/core/) |
| **Deliverable 2 & Steps 2–7** | Fixed-length sequence GA (`path_goal_test`, `conflict_number`, piecewise `fitness`, `point`/`swap`/`reverse` + lethal handling, `select()` length-`N` mating pool) | [`python/sandbox_puzzle/solvers/genetic.py`](python/sandbox_puzzle/solvers/genetic.py) & [`docs/js/solvers/genetic.js`](docs/js/solvers/genetic.js) |
| **Deliverable 3** | 4-Family Search Suite (`BFS`, `UCS`, `DFS`, `DLS`, `IDDFS`, `Greedy`, `A*`, `RBFS`, `Weighted A*`, `HC` 3×, `SA`, `Local Beam`, `GA`) | [`python/sandbox_puzzle/solvers/`](python/sandbox_puzzle/solvers/) & [`docs/js/solvers/`](docs/js/solvers/) |
| **Deliverable 4** | Problem Formulation, Heuristic Admissibility Proofs & **7-Step GA Design Walkthrough** | [`reports/PROBLEM_AND_FORMULATION.md`](reports/PROBLEM_AND_FORMULATION.md), [`reports/HEURISTICS_AND_DESIGN.md`](reports/HEURISTICS_AND_DESIGN.md), [`reports/GA_SEVEN_STEP_DESIGN.md`](reports/GA_SEVEN_STEP_DESIGN.md) |
| **Deliverable 5** | 100-Instance GA vs. A*/UCS Evaluation, GA Ablations & Figure Generator | [`python/evaluate_report.py`](python/evaluate_report.py) & [`python/benchmark.py`](python/benchmark.py) |
| **Deliverable 6** | Full 100-Problem Empirical Report & Publication Figures | [`reports/EVALUATION_AND_REPORT.md`](reports/EVALUATION_AND_REPORT.md) & [`reports/figures/`](reports/figures/) |
| **Deliverable 7** | AI Chat Transcripts + Interactive 2D/3D Web Studio + Automated Python & JS Tests | [`reports/AI_CHAT_TRANSCRIPTS.md`](reports/AI_CHAT_TRANSCRIPTS.md), [`docs/index.html`](docs/index.html), [`python/tests/`](python/tests/), [`docs/js/tests/run_tests.mjs`](docs/js/tests/run_tests.mjs) |

---

## Project Structure

```text
Sandbox-Puzzle/
├── .gitignore
├── README.md
├── docs/                           # GitHub Pages zero-backend, zero-CDN static web app
│   ├── index.html
│   ├── styles/main.css
│   └── js/
│       ├── core/                   # SeededRNG, SandboxEnvironment, Heuristics, SolverBase
│       ├── solvers/                # Uninformed, Informed, Local, Genetic (Steps 2–7), AsyncRunner
│       ├── ui/                     # Board2D, Board3D, SVG Charts, Playback, App controller
│       └── tests/run_tests.mjs     # Node.js unit test suite
├── python/                         # Zero-dependency Python 3 core OOP engine
│   ├── sandbox_puzzle/             # SandState, SandAction, SandboxEnvironment, Heuristics, Solvers
│   ├── cli.py                      # Interactive CLI demo
│   ├── benchmark.py                # Multi-seed JSON/CSV benchmark runner
│   ├── evaluate_report.py          # 100-instance GA vs. A*/UCS suite + ablations + PNG figures
│   └── tests/                      # Python unittest suite
└── reports/                        # Academic English Markdown reports, datasets & figures
    ├── PROBLEM_AND_FORMULATION.md
    ├── HEURISTICS_AND_DESIGN.md
    ├── GA_SEVEN_STEP_DESIGN.md
    ├── EVALUATION_AND_REPORT.md
    ├── AI_CHAT_TRANSCRIPTS.md
    ├── evaluation_results.json
    └── figures/
```

---

## Quick Start & Verification Commands

### 1. Python CLI, Evaluation & Unit Tests

Run from `Sandbox-Puzzle/python`:

```powershell
# Run all Python unit tests
python -m unittest discover -s tests -v

# Solve a preset via CLI (A* with Network Bound)
python cli.py --preset medium --algorithm astar --heuristic network_bound --trace

# Run the 7-Step Darwinian Genetic Algorithm via CLI
python cli.py --preset medium --algorithm ga --pop-size 80 --seq-len 28 --generations 120 --ga-selection tournament --ga-crossover two_point --ga-mutation point --ga-lethal resample --seed 42 --trace

# Run the 100-instance evaluation & generate all figures in reports/figures/
python evaluate_report.py --instances 100 --json-out ../reports/evaluation_results.json --figures-dir ../reports/figures
```

### 2. JavaScript Unit Tests (Node.js)

Run from `Sandbox-Puzzle`:

```powershell
node --test docs/js/tests/run_tests.mjs
```

### 3. Local & GitHub Pages Web Studio

```powershell
python -m http.server 8765 -d docs
```

Open `http://localhost:8765` locally. For GitHub Pages, publish the `/docs` folder on branch `main` (live URL: `https://srgtsajjad.github.io/Sandbox-Puzzle/`).
