/**
 * Admissible heuristics, conflict metrics, and Darwinian GA fitness evaluator.
 */

export function conflictNumber(state) {
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < state.boxes.length; i++) {
    sum += state.boxes[i];
    if (state.boxes[i] > 0) cnt++;
  }
  return sum + cnt;
}

export function sandUnitsMetric(state) {
  return state.totalSand;
}

export function cutBound(env, state) {
  let sandAbove = 0;
  let bound = 0;
  for (let row = 0; row < env.rows; row++) {
    sandAbove += state.boxes[2 * row] + state.boxes[2 * row + 1];
    if (sandAbove > 0 && !((state.opened >> (2 * row)) & 3)) {
      bound += 3;
    }
  }
  return bound;
}

export function networkBound(env, state) {
  let costs = new Map([[0, 0]]);
  for (let row = 0; row < env.rows; row++) {
    const srcL = state.boxes[2 * row] > 0 ? 1 : 0;
    const srcR = state.boxes[2 * row + 1] > 0 ? 2 : 0;
    const source = srcL | srcR;
    const openedPair = (state.opened >> (2 * row)) & 3;
    const nextCosts = new Map();

    for (const [incoming, partialCost] of costs.entries()) {
      const required = incoming | source;
      const choices = [[required, 0]];
      if (required !== 0) {
        choices.push([1, 1], [2, 1], [3, 1]);
      }
      for (const [outgoing, sideCost] of choices) {
        let missing = outgoing & ~openedPair;
        let verticalCost = 0;
        if (missing & 1) verticalCost += 3;
        if (missing & 2) verticalCost += 3;
        const candidate = partialCost + sideCost + verticalCost;
        const prev = nextCosts.get(outgoing);
        if (prev === undefined || candidate < prev) {
          nextCosts.set(outgoing, candidate);
        }
      }
    }
    costs = nextCosts;
  }
  let best = Infinity;
  for (const v of costs.values()) {
    if (v < best) best = v;
  }
  return best === Infinity ? 0 : best;
}

export const HEURISTIC_REGISTRY = {
  cut_bound: cutBound,
  network_bound: networkBound,
};

export function getHeuristic(name = "network_bound") {
  const fn = HEURISTIC_REGISTRY[String(name).toLowerCase()];
  if (!fn) throw new Error(`Unknown heuristic: ${name}`);
  return fn;
}

export const SCALE_FUNCTIONS = {
  linear: (x) => x,
  sqrt: (x) => Math.sqrt(Math.max(0, x)),
  log: (x) => Math.log1p(Math.max(0, x)),
};

export class FitnessConfig {
  constructor({
    largeConstant = 10000,
    baseConstant = 2000,
    w1 = 40,
    w2 = 1,
    wInv = 10,
    scaleMode = "linear",
    heuristicName = "network_bound",
  } = {}) {
    this.largeConstant = Number(largeConstant);
    this.baseConstant = Number(baseConstant);
    this.w1 = Number(w1);
    this.w2 = Number(w2);
    this.wInv = Number(wInv);
    this.scaleMode = scaleMode;
    this.heuristicName = heuristicName;
  }
}

export class Evaluator {
  constructor(environment, fitnessConfig = null) {
    this.env = environment;
    this.config = fitnessConfig || new FitnessConfig();
    this.heuristicFn = getHeuristic(this.config.heuristicName);
    this.scaleFn = SCALE_FUNCTIONS[this.config.scaleMode] || SCALE_FUNCTIONS.linear;
  }

  evaluateSequence(initialState, sequence, recordTrajectory = false) {
    return this.env.executeSequence(initialState, sequence, conflictNumber, recordTrajectory);
  }

  fitness(initialState, sequence, recordTrajectory = false) {
    const evalRes = this.evaluateSequence(initialState, sequence, recordTrajectory);
    const cfg = this.config;
    const sf = this.scaleFn;
    let score;
    if (evalRes.solved) {
      score = cfg.largeConstant - evalRes.pathCost;
    } else {
      const penalty =
        cfg.w1 * sf(evalRes.minConflictAlongPath) +
        cfg.w2 * sf(evalRes.pathCost) +
        cfg.wInv * evalRes.invalidMoves;
      score = Math.max(1, cfg.baseConstant - penalty);
    }
    return { fitness: score, evaluation: evalRes };
  }
}
