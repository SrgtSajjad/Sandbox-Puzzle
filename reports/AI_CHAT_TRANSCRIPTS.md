# AI Chat Transcripts (Deliverable 7)

This log documents the chronological user prompts and engineering design/implementation milestones for the **Two-Column Sand-Door Puzzle (`Sandbox-Puzzle`)** University AI Course project.

---

## Prompt 1 — Initial Greeting
- **User:** `سلام`
- **Assistant:** Greeted the user and offered assistance with the AI workspace projects.

---

## Prompt 2 — Full Project Specification & Architecture Planning (`/plan`)
- **User:** Requested a brand-new, complete, academic-grade University AI Course project inside `Sandbox-Puzzle` (without modifying the older `Sandbox Puzzle` folder), structured cleanly like `15-Puzzle`:
  1. Exact OOP Sandbox Puzzle Environment (`SandState`, `SandAction`, `SandboxEnvironment`, `Node`, `Evaluator`, `Solver`, `GeneticAlgorithmSolver`) in Python and JavaScript with bottom-to-top settling physics, automatic closing of unfed empty doors, non-uniform step costs (`side = 1`, `down = 1 + 2*(before + after)`), goal test, and deterministic random valid state generator.
  2. Complete 7-Step Genetic Algorithm formulation: fixed-length action sequences with early goal halting (`Step 2`), `path_goal_test` (`Step 3`), `conflict_number` & `min_conflict_along_path` (`Step 4`), piecewise `fitness` with `Large_constant` & `"linear" | "sqrt" | "log"` scaling (`Step 5`), `point` / `swap` / `reverse` mutations, lethal mutation handling (`resample`, `zero_fitness`, `repair`), `single_point` / `two_point` crossover (`Step 6`), and `select()` returning a length-`N` mating pool paired consecutively (`Step 7`).
  3. Search solvers across all 4 AI families (`BFS`, `UCS`, `DFS`, `DLS`, `IDDFS`, `Greedy`, `A*`, `RBFS`, `Weighted A*`, `HC` 3×, `Simulated Annealing`, `Local Beam`, `GA`).
  4. Zero-CDN static 2D/3D GitHub Pages web studio (`docs/`) with clickable 2D & 3D glass apparatus, Manual Play HUD, `Solve At All Cost`, live `Compare All Algorithms` + `Terminate`, GA convergence charts, and Custom Board Editor.
  5. 100-instance evaluation suite (`python/evaluate_report.py`) comparing GA against exact `A* / UCS` optima, computing GA successes/100, % optimal among successes, and mean `GA_Path_cost / optimum_path_cost` (all 100 vs. solved only), plus ablations, Matplotlib figures, and academic English Markdown reports.
- **Assistant:** Inspected `15-Puzzle` and `Sandbox Puzzle` to align conventions and domain physics, and produced [implementation_plan.md](file:///C:/Users/Asus/.gemini/antigravity/brain/e91de717-cd49-4b06-96f2-3242ca871caf/implementation_plan.md) detailing `conflict_number = sum(boxes) + count(b > 0)`, unsolved cost conventions, 3× minimum-vertical-cost admissible bounds (`cut_bound` and `network_bound`), and the full module breakdown.

---

## Prompt 3 & 4 — Plan Approval (`Proceed`)
- **User:** Approved the plan (`Proceed`).
- **Assistant:**
  - Built the OOP Python engine (`python/sandbox_puzzle/`), 4 solver families, `cli.py`, `benchmark.py`, `evaluate_report.py`, and `python/tests/` (17 unit tests).
  - Built the parity JavaScript engine (`docs/js/core/`, `docs/js/solvers/`), interactive 2D/3D web studio (`docs/index.html`, `docs/styles/main.css`, `docs/js/ui/`), and Node.js test suite (`docs/js/tests/run_tests.mjs`).
  - Verified mathematical admissibility of the `3 * vertical_cost + side_cost` tightening for `cut_bound` and `network_bound` plus left-right mirror-symmetry deduplication in `A*`, accelerating 5-row optimal search across all 100 random evaluation instances.
  - Executed Python & Node.js test suites, ran the 100-instance evaluation & ablation script to generate all figures and `reports/EVALUATION_AND_REPORT.md`, and verified the live `docs/` web studio in a real browser.
