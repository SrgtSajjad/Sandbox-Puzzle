import { SearchMetrics, SearchResult, nowMs } from "../core/solver_base.js";
import { GAConfig, GeneticAlgorithmSolver } from "./genetic.js";
import { AStarSolver, GreedyBestFirstSolver, RBFSSolver, WeightedAStarSolver } from "./informed.js";
import { HillClimbingSolver, LocalBeamSolver, SimulatedAnnealingSolver } from "./local.js";
import { BFSSolver, DFSSolver, IDDFSSolver, UCSSolver } from "./uninformed.js";

export function yieldToUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Guaranteed non-blocking solver strategy for any valid Sandbox board:
 *   1. Optimal A* (network_bound)
 *   2. Optimal UCS fallback if needed
 *   3. Weighted A* (w=1.8) escalation for huge custom boards
 */
export async function solveAtAllCostAsync(env, initialState, { signal = null, onProgress = null } = {}) {
  const totalStart = nowMs();
  let accumulatedNodes = 0;

  const phases = [
    {
      label: "Optimal via A* (network_bound)",
      create: () => new AStarSolver(env, { heuristic: "network_bound", maxNodes: 200000, maxTimeMs: 6000 }),
    },
    {
      label: "Optimal via UCS",
      create: () => new UCSSolver(env, { maxNodes: 200000, maxTimeMs: 6000 }),
    },
    {
      label: "Best-effort via Weighted A* (w=1.8)",
      create: () => new WeightedAStarSolver(env, { heuristic: "network_bound", weight: 1.8, maxNodes: 250000, maxTimeMs: 6000 }),
    },
  ];

  let lastResult = null;
  for (let i = 0; i < phases.length; i++) {
    if (signal?.aborted) break;
    const phase = phases[i];
    const solver = phase.create();

    if (onProgress) {
      onProgress({
        phaseIndex: i + 1,
        totalPhases: phases.length,
        phaseLabel: phase.label,
        nodesExpanded: accumulatedNodes,
        elapsedMs: nowMs() - totalStart,
      });
    }
    await yieldToUI();

    const res = await solver.solveAsync(initialState, {
      signal,
      chunkSize: 1500,
      onProgress: (prog) => {
        if (onProgress) {
          onProgress({
            phaseIndex: i + 1,
            totalPhases: phases.length,
            phaseLabel: phase.label,
            nodesExpanded: accumulatedNodes + prog.nodesExpanded,
            elapsedMs: nowMs() - totalStart,
          });
        }
      },
    });

    accumulatedNodes += res.metrics.nodesExpanded;
    lastResult = res;
    if (res.solved || signal?.aborted) {
      res.metrics.extra.solve_mode = phase.label;
      res.metrics.extra.total_nodes_across_phases = accumulatedNodes;
      res.metrics.elapsedMs = nowMs() - totalStart;
      return res;
    }
  }

  if (lastResult) {
    lastResult.metrics.extra.solve_mode = "Stopped / Budget Reached";
    lastResult.metrics.elapsedMs = nowMs() - totalStart;
    return lastResult;
  }

  return new SearchResult({
    algorithm: "Solve At All Cost",
    category: "informed",
    status: "terminated",
    solved: false,
    initialState,
    finalState: initialState,
    actions: [],
    pathCost: 0,
    heuristicName: "network_bound",
    metrics: new SearchMetrics({ elapsedMs: nowMs() - totalStart }),
  });
}

/**
 * Run all 4 AI search families asynchronously on the current Sandbox board,
 * streaming live rows and supporting instant mid-run AbortSignal termination.
 */
export async function runBenchmarkSuiteAsync(
  env,
  board,
  { gaSeed = 42, signal = null, onSolverStart = null, onSolverFinish = null } = {}
) {
  const specs = [
    { label: "BFS", category: "uninformed", create: () => new BFSSolver(env, { maxNodes: 30000, maxTimeMs: 1200 }) },
    { label: "UCS", category: "uninformed", create: () => new UCSSolver(env, { maxNodes: 30000, maxTimeMs: 1200 }) },
    { label: "DFS", category: "uninformed", create: () => new DFSSolver(env, { maxNodes: 30000, maxTimeMs: 1200 }) },
    { label: "IDDFS", category: "uninformed", create: () => new IDDFSSolver(env, { maxDepth: 22, maxNodes: 40000, maxTimeMs: 1200 }) },
    { label: "Greedy (network_bound)", category: "informed", create: () => new GreedyBestFirstSolver(env, { heuristic: "network_bound", maxNodes: 30000, maxTimeMs: 1200 }) },
    { label: "A* (cut_bound)", category: "informed", create: () => new AStarSolver(env, { heuristic: "cut_bound", maxNodes: 60000, maxTimeMs: 1800 }) },
    { label: "A* (network_bound)", category: "informed", create: () => new AStarSolver(env, { heuristic: "network_bound", maxNodes: 60000, maxTimeMs: 1800 }) },
    { label: "RBFS (network_bound)", category: "informed", create: () => new RBFSSolver(env, { heuristic: "network_bound", maxNodes: 60000, maxTimeMs: 1800 }) },
    { label: "Weighted A* (w=1.5)", category: "informed", create: () => new WeightedAStarSolver(env, { heuristic: "network_bound", weight: 1.5, maxNodes: 60000, maxTimeMs: 1800 }) },
    { label: "HC (Steepest)", category: "local", create: () => new HillClimbingSolver(env, { variant: "steepest", heuristic: "network_bound", seed: gaSeed }) },
    { label: "Simulated Annealing", category: "local", create: () => new SimulatedAnnealingSolver(env, { heuristic: "network_bound", maxIterations: 2000, seed: gaSeed }) },
    { label: "Local Beam (k=12)", category: "local", create: () => new LocalBeamSolver(env, { heuristic: "network_bound", beamWidth: 12 }) },
    {
      label: "Genetic Algorithm",
      category: "evolutionary",
      create: () =>
        new GeneticAlgorithmSolver(
          env,
          new GAConfig({
            populationSize: 80,
            sequenceLength: 28,
            numGenerations: 100,
            selectionMethod: "tournament",
            tournamentK: 4,
            crossoverType: "two_point",
            mutationType: "point",
            seed: gaSeed,
          })
        ),
    },
  ];

  const results = [];
  for (let i = 0; i < specs.length; i++) {
    if (signal?.aborted) break;
    const spec = specs[i];
    if (onSolverStart) onSolverStart({ index: i, total: specs.length, label: spec.label, category: spec.category });
    await yieldToUI();

    const solver = spec.create();
    const res = await solver.solveAsync(board, { signal, chunkSize: 1500 });
    res.algorithm = spec.label;
    results.push(res);

    if (onSolverFinish) onSolverFinish({ index: i, total: specs.length, result: res });
    await yieldToUI();
  }
  return results;
}
