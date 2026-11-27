import assert from "node:assert/strict";
import test from "node:test";
import { MinHeap } from "../core/solver_base.js";
import { Evaluator, FitnessConfig, conflictNumber, cutBound, networkBound } from "../core/heuristics.js";
import { SandAction, SandState, SandboxEnvironment } from "../core/sandbox.js";
import { runBenchmarkSuiteAsync, solveAtAllCostAsync } from "../solvers/async_runner.js";
import { GAConfig, GeneticAlgorithmSolver } from "../solvers/genetic.js";
import { AStarSolver, GreedyBestFirstSolver, RBFSSolver, WeightedAStarSolver } from "../solvers/informed.js";
import { HillClimbingSolver, LocalBeamSolver, SimulatedAnnealingSolver } from "../solvers/local.js";
import { BFSSolver, DFSSolver, DLSSolver, IDDFSSolver, UCSSolver } from "../solvers/uninformed.js";

test("Sandbox physics: settling, auto-close, side gate, non-uniform cost", () => {
  const env = new SandboxEnvironment(5);
  const s0 = new SandState({ boxes: [0, 0, 0, 0, 0, 0, 2, 0, 1, 0], opened: 0 });
  const a1 = new SandAction("down", 6);
  const s1 = env.result(s0, a1);
  assert.equal(s1.boxes[6], 1);
  assert.equal(s1.boxes[8], 2);
  assert.equal(env.stepCost(s0, a1, s1), 7);

  const a2 = new SandAction("down", 8);
  const s2 = env.result(s1, a2);
  assert.equal(env.goalTest(s2), true);
  assert.equal(s2.opened, 0);

  const sideState = new SandState({ boxes: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
  const sSide = env.result(sideState, new SandAction("side", 0));
  assert.deepEqual(Array.from(sSide.boxes.slice(0, 2)), [1, 1]);
  assert.equal(env.stepCost(sideState, new SandAction("side", 0), sSide), 1);
});

test("Conflict number, heuristics admissibility, and piecewise fitness", () => {
  const env = new SandboxEnvironment(5);
  const empty = new SandState({ boxes: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
  assert.equal(conflictNumber(empty), 0);

  const s = env.getPreset("easy");
  assert.ok(conflictNumber(s) > 0);
  const ucs = new UCSSolver(env).solve(s);
  assert.equal(ucs.solved, true);
  assert.ok(cutBound(env, s) <= networkBound(env, s));
  assert.ok(networkBound(env, s) <= ucs.pathCost);

  const ev = new Evaluator(env, new FitnessConfig({ scaleMode: "sqrt" }));
  const solvedFit = ev.fitness(s, ucs.actions);
  const unsolvedFit = ev.fitness(s, []);
  assert.ok(solvedFit.fitness > unsolvedFit.fitness);
});

test("GA Steps 2-7: pathGoalTest, reverse & lethal mutations, length-N mating pool", () => {
  const env = new SandboxEnvironment(5);
  const s0 = env.getPreset("easy");
  const ga = new GeneticAlgorithmSolver(
    env,
    new GAConfig({
      populationSize: 40,
      sequenceLength: 20,
      numGenerations: 50,
      mutationType: "reverse",
      lethalMode: "resample",
      seed: 42,
    })
  );
  const pop = ga.generatePopulation(s0);
  assert.equal(pop.length, 40);
  const pool = ga.select(s0, pop);
  assert.equal(pool.length, 40);
  const res = ga.solve(s0);
  assert.equal(res.solved, true);
  assert.equal(env.pathGoalTest(s0, res.actions), true);
});

test("All 4 solver families and async Solve At All Cost / AbortSignal", async () => {
  const env = new SandboxEnvironment(5);
  const s0 = env.getPreset("easy");

  const ucs = new UCSSolver(env).solve(s0);
  const astar = new AStarSolver(env, { heuristic: "network_bound" }).solve(s0);
  const rbfs = new RBFSSolver(env, { heuristic: "network_bound" }).solve(s0);
  assert.equal(astar.pathCost, ucs.pathCost);
  assert.equal(rbfs.pathCost, ucs.pathCost);

  // Verify MinHeap ordering and exact medium preset optimal cost = 52 (matching Python)
  const heap = new MinHeap((a, b) => a - b);
  for (let i = 0; i < 100; i++) heap.push((i * 37) % 53);
  let prev = -Infinity;
  while (heap.size > 0) {
    const v = heap.pop();
    assert.ok(v >= prev);
    prev = v;
  }
  const med = env.getPreset("medium");
  const ucsMed = new UCSSolver(env).solve(med);
  const astarMed = new AStarSolver(env, { heuristic: "network_bound" }).solve(med);
  const wastarMed = new WeightedAStarSolver(env, { weight: 1.5 }).solve(med);
  assert.equal(ucsMed.pathCost, 52);
  assert.equal(astarMed.pathCost, 52);
  assert.ok(wastarMed.pathCost >= 52);

  for (const solver of [
    new BFSSolver(env),
    new DFSSolver(env),
    new DLSSolver(env, { maxDepth: 12 }),
    new IDDFSSolver(env),
    new GreedyBestFirstSolver(env),
    new WeightedAStarSolver(env, { weight: 1.5 }),
    new HillClimbingSolver(env, { variant: "steepest" }),
    new SimulatedAnnealingSolver(env),
    new LocalBeamSolver(env, { beamWidth: 8 }),
  ]) {
    const res = solver.solve(s0);
    assert.ok(res.algorithm.length > 0);
  }

  const allCostRes = await solveAtAllCostAsync(env, env.getPreset("medium"));
  assert.equal(allCostRes.solved, true);

  const ac = new AbortController();
  ac.abort();
  const aborted = await runBenchmarkSuiteAsync(env, s0, { signal: ac.signal });
  assert.equal(aborted.length, 0);
});
