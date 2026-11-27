import { conflictNumber, getHeuristic } from "../core/heuristics.js";
import { SeededRNG } from "../core/rng.js";
import { SearchMetrics, SearchResult, Solver, nowMs } from "../core/solver_base.js";

function yieldUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export class HillClimbingSolver extends Solver {
  constructor(env, { variant = "steepest", heuristic = "network_bound", maxSteps = 400, restarts = 20, seed = 42 } = {}) {
    super(env);
    this.variant = variant;
    this.name = `HC (${variant})`;
    this.category = "local";
    this.heuristicName = heuristic;
    this.hFn = getHeuristic(heuristic);
    this.maxSteps = maxSteps;
    this.restarts = restarts;
    this.rng = new SeededRNG(seed);
  }

  _climb(startState, metrics, t0) {
    let state = startState;
    let cost = 0;
    const taken = [];

    for (let step = 0; step < this.maxSteps; step++) {
      if (this.env.goalTest(state)) break;
      const actions = this.env.validActions(state);
      if (actions.length === 0) break;
      const currentH = this.hFn(this.env, state);
      metrics.nodesExpanded++;

      let chosenAction = null;
      let chosenState = null;

      if (this.variant === "stochastic") {
        const improving = [];
        for (const act of actions) {
          const succ = this.env.result(state, act);
          const h = this.hFn(this.env, succ);
          metrics.nodesGenerated++;
          if (h < currentH) improving.push([act, succ]);
        }
        if (improving.length === 0) break;
        [chosenAction, chosenState] = this.rng.choice(improving);
      } else {
        let bestH = currentH;
        for (const act of actions) {
          const succ = this.env.result(state, act);
          const h = this.hFn(this.env, succ);
          metrics.nodesGenerated++;
          if (h < bestH) {
            bestH = h;
            chosenAction = act;
            chosenState = succ;
          }
        }
        if (!chosenAction) break;
      }

      cost += this.env.stepCost(state, chosenAction, chosenState);
      taken.push(chosenAction);
      state = chosenState;
    }

    const solved = this.env.goalTest(state);
    metrics.elapsedMs = nowMs() - t0;
    return new SearchResult({
      algorithm: this.name, category: this.category,
      status: solved ? "solved" : "local_optimum", solved,
      initialState: startState, finalState: state, actions: taken, pathCost: cost,
      metrics, heuristicName: this.heuristicName,
    });
  }

  solve(initialState) {
    const t0 = nowMs();
    const metrics = new SearchMetrics();

    if (this.variant === "random_restart") {
      let bestRes = null;
      for (let r = 0; r < this.restarts; r++) {
        const s = r === 0 ? initialState : this.env.generateRandomState(this.rng.randInt(1, 999999));
        const res = this._climb(s, metrics, t0);
        if (res.solved) {
          if (r > 0) res.actions = [];
          res.initialState = initialState;
          res.metrics.elapsedMs = nowMs() - t0;
          return res;
        }
        if (!bestRes || conflictNumber(res.finalState) < conflictNumber(bestRes.finalState)) {
          bestRes = res;
        }
      }
      if (bestRes) {
        bestRes.actions = [];
        bestRes.initialState = initialState;
        bestRes.metrics.elapsedMs = nowMs() - t0;
        return bestRes;
      }
    }
    return this._climb(initialState, metrics, t0);
  }

  async solveAsync(initialState, { signal = null } = {}) {
    if (signal?.aborted) return this.notFoundResult(initialState, this.heuristicName, new SearchMetrics(), "terminated");
    await yieldUI();
    return this.solve(initialState);
  }
}

export class SimulatedAnnealingSolver extends Solver {
  constructor(env, { heuristic = "network_bound", maxIterations = 2500, initialTemp = 50, coolingRate = 0.995, seed = 42 } = {}) {
    super(env);
    this.name = "Simulated Annealing";
    this.category = "local";
    this.heuristicName = heuristic;
    this.hFn = getHeuristic(heuristic);
    this.maxIterations = maxIterations;
    this.initialTemp = initialTemp;
    this.coolingRate = coolingRate;
    this.rng = new SeededRNG(seed);
  }

  solve(initialState) {
    const t0 = nowMs();
    const metrics = new SearchMetrics();
    let state = initialState;
    let cost = 0;
    const taken = [];
    let currentH = this.hFn(this.env, state);
    let bestState = state;
    let bestH = currentH;
    let bestActions = [];
    let bestCost = 0;
    let temp = this.initialTemp;

    for (let it = 0; it < this.maxIterations; it++) {
      if (this.env.goalTest(state)) break;
      const actions = this.env.validActions(state);
      if (actions.length === 0) break;

      const act = this.rng.choice(actions);
      const nextState = this.env.result(state, act);
      const nextH = this.hFn(this.env, nextState);
      metrics.nodesExpanded++;
      metrics.nodesGenerated++;

      const delta = nextH - currentH;
      if (delta < 0 || (temp > 0.01 && this.rng.random() < Math.exp(-delta / temp))) {
        cost += this.env.stepCost(state, act, nextState);
        taken.push(act);
        state = nextState;
        currentH = nextH;
        if (currentH < bestH) {
          bestH = currentH;
          bestState = state;
          bestActions = taken.slice();
          bestCost = cost;
        }
      }
      temp *= this.coolingRate;
    }

    let solved = this.env.goalTest(state);
    let finalActions = taken;
    let finalCost = cost;
    if (!solved && this.env.goalTest(bestState)) {
      state = bestState;
      finalActions = bestActions;
      finalCost = bestCost;
      solved = true;
    }
    metrics.elapsedMs = nowMs() - t0;
    return new SearchResult({
      algorithm: this.name, category: this.category,
      status: solved ? "solved" : "local_optimum", solved,
      initialState, finalState: state, actions: finalActions, pathCost: finalCost,
      metrics, heuristicName: this.heuristicName,
    });
  }

  async solveAsync(initialState, { signal = null } = {}) {
    if (signal?.aborted) return this.notFoundResult(initialState, this.heuristicName, new SearchMetrics(), "terminated");
    await yieldUI();
    return this.solve(initialState);
  }
}

export class LocalBeamSolver extends Solver {
  constructor(env, { heuristic = "network_bound", beamWidth = 16, maxSteps = 150 } = {}) {
    super(env);
    this.name = `Local Beam (k=${beamWidth})`;
    this.category = "local";
    this.heuristicName = heuristic;
    this.hFn = getHeuristic(heuristic);
    this.beamWidth = beamWidth;
    this.maxSteps = maxSteps;
  }

  solve(initialState) {
    const t0 = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - t0;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics, heuristicName: this.heuristicName,
      });
    }

    let beam = [{ h: this.hFn(this.env, initialState), state: initialState, cost: 0, path: [] }];
    for (let step = 0; step < this.maxSteps; step++) {
      const candidates = [];
      const seen = new Set();
      for (const entry of beam) {
        metrics.nodesExpanded++;
        for (const act of this.env.validActions(entry.state)) {
          const succ = this.env.result(entry.state, act);
          const key = succ.hash();
          if (seen.has(key)) continue;
          seen.add(key);
          const h = this.hFn(this.env, succ);
          const c = entry.cost + this.env.stepCost(entry.state, act, succ);
          const newPath = entry.path.concat([act]);
          metrics.nodesGenerated++;
          if (this.env.goalTest(succ)) {
            metrics.elapsedMs = nowMs() - t0;
            return new SearchResult({
              algorithm: this.name, category: this.category, status: "solved", solved: true,
              initialState, finalState: succ, actions: newPath, pathCost: c, metrics, heuristicName: this.heuristicName,
            });
          }
          candidates.push({ h, state: succ, cost: c, path: newPath });
        }
      }
      if (candidates.length === 0) break;
      candidates.sort((a, b) => a.h - b.h || a.cost - b.cost);
      beam = candidates.slice(0, this.beamWidth);
    }

    const best = beam[0] || { state: initialState, cost: 0, path: [] };
    metrics.elapsedMs = nowMs() - t0;
    return new SearchResult({
      algorithm: this.name, category: this.category, status: "local_optimum", solved: false,
      initialState, finalState: best.state, actions: best.path, pathCost: best.cost,
      metrics, heuristicName: this.heuristicName,
    });
  }

  async solveAsync(initialState, { signal = null } = {}) {
    if (signal?.aborted) return this.notFoundResult(initialState, this.heuristicName, new SearchMetrics(), "terminated");
    await yieldUI();
    return this.solve(initialState);
  }
}
