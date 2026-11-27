import { Evaluator, FitnessConfig } from "../core/heuristics.js";
import { SeededRNG } from "../core/rng.js";
import { actionUniverse } from "../core/sandbox.js";
import { SearchMetrics, SearchResult, Solver, nowMs } from "../core/solver_base.js";

function yieldUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export class GAConfig {
  constructor({
    populationSize = 80,
    sequenceLength = 28,
    numGenerations = 120,
    mutationRate = 0.25,
    crossoverRate = 0.85,
    crossoverType = "two_point",
    mutationType = "point",
    selectionMethod = "tournament",
    tournamentK = 4,
    elitismCount = 2,
    lethalMode = "resample",
    stagnationPatience = 25,
    seed = 42,
    fitnessConfig = null,
  } = {}) {
    this.populationSize = Number(populationSize);
    this.sequenceLength = Number(sequenceLength);
    this.numGenerations = Number(numGenerations);
    this.mutationRate = Number(mutationRate);
    this.crossoverRate = Number(crossoverRate);
    this.crossoverType = crossoverType;
    this.mutationType = mutationType;
    this.selectionMethod = selectionMethod;
    this.tournamentK = Number(tournamentK);
    this.elitismCount = Number(elitismCount);
    this.lethalMode = lethalMode;
    this.stagnationPatience = Number(stagnationPatience);
    this.seed = Number(seed);
    this.fitnessConfig = fitnessConfig || new FitnessConfig();
  }
}

export class GeneticAlgorithmSolver extends Solver {
  constructor(environment, config = null) {
    super(environment);
    this.name = "Genetic Algorithm";
    this.category = "evolutionary";
    this.config = config || new GAConfig();
    this.evaluator = new Evaluator(environment, this.config.fitnessConfig);
    this.rng = new SeededRNG(this.config.seed);
    this._allActions = actionUniverse(environment.rows);
  }

  _validRandomSequence(initialState) {
    const seq = [];
    let state = initialState;
    for (let i = 0; i < this.config.sequenceLength; i++) {
      if (this.env.goalTest(state)) {
        seq.push(this.rng.choice(this._allActions));
        continue;
      }
      const legal = this.env.validActions(state);
      if (legal.length === 0) {
        seq.push(this.rng.choice(this._allActions));
        continue;
      }
      const act = this.rng.choice(legal);
      seq.push(act);
      state = this.env.result(state, act);
    }
    return seq;
  }

  generatePopulation(initialState) {
    const pop = [];
    for (let i = 0; i < this.config.populationSize; i++) {
      pop.push(this._validRandomSequence(initialState));
    }
    return pop;
  }

  fitness(initialState, sequence) {
    const res = this.evaluator.fitness(initialState, sequence);
    if (res.evaluation.isLethal && this.config.lethalMode === "zero_fitness") {
      return { fitness: 0.0, evaluation: res.evaluation };
    }
    return res;
  }

  _roulettePickIndex(scores) {
    const minScore = Math.min(...scores);
    const shift = minScore <= 0 ? 1.0 - minScore : 0.0;
    const weights = scores.map((s) => Math.max(0, s + shift));
    const total = weights.reduce((a, b) => a + b, 0);
    if (total <= 0) return this.rng.randRange(scores.length);
    const threshold = this.rng.random() * total;
    let cum = 0;
    for (let i = 0; i < weights.length; i++) {
      cum += weights[i];
      if (cum >= threshold) return i;
    }
    return weights.length - 1;
  }

  _tournamentPickIndex(scores) {
    const k = Math.min(Math.max(1, this.config.tournamentK), scores.length);
    const indices = Array.from({ length: scores.length }, (_, i) => i);
    const candidates = this.rng.sample(indices, k);
    let bestIdx = candidates[0];
    for (let i = 1; i < candidates.length; i++) {
      if (scores[candidates[i]] > scores[bestIdx]) bestIdx = candidates[i];
    }
    return bestIdx;
  }

  select(initialState, population, evaluated = null) {
    const results = evaluated || population.map((seq) => this.fitness(initialState, seq));
    const scores = results.map((r) => r.fitness);
    const n = population.length;
    const method = this.config.selectionMethod.toLowerCase();
    const pool = [];
    for (let i = 0; i < n; i++) {
      const idx = method === "roulette" ? this._roulettePickIndex(scores) : this._tournamentPickIndex(scores);
      pool.push(population[idx].slice());
    }
    return pool;
  }

  static pairMatingPool(pool) {
    const pairs = [];
    for (let i = 0; i < pool.length - 1; i += 2) {
      pairs.push([pool[i].slice(), pool[i + 1].slice()]);
    }
    return pairs;
  }

  _rawCrossover(parentA, parentB) {
    const length = Math.min(parentA.length, parentB.length);
    if (length < 2 || this.rng.random() > this.config.crossoverRate) {
      return [parentA.slice(), parentB.slice()];
    }
    const ctype = this.config.crossoverType.toLowerCase();
    if (ctype === "single_point") {
      const pt = this.rng.randInt(1, length - 1);
      return [
        parentA.slice(0, pt).concat(parentB.slice(pt)),
        parentB.slice(0, pt).concat(parentA.slice(pt)),
      ];
    }
    if (ctype === "two_point") {
      let p1 = 1;
      let p2 = 1;
      if (length > 2) {
        const cuts = Array.from({ length: length - 1 }, (_, i) => i + 1);
        [p1, p2] = this.rng.sample(cuts, 2).sort((a, b) => a - b);
      }
      return [
        parentA.slice(0, p1).concat(parentB.slice(p1, p2), parentA.slice(p2)),
        parentB.slice(0, p1).concat(parentA.slice(p1, p2), parentB.slice(p2)),
      ];
    }
    throw new Error(`Unknown crossover type: ${this.config.crossoverType}`);
  }

  _repairSequence(initialState, sequence) {
    let state = initialState;
    const repaired = [];
    for (const action of sequence) {
      if (this.env.goalTest(state)) {
        repaired.push(action);
        continue;
      }
      const legal = this.env.validActions(state);
      if (legal.length === 0) {
        repaired.push(action);
        continue;
      }
      const isLegal = legal.some((a) => a.equals(action));
      const chosen = isLegal ? action : this.rng.choice(legal);
      repaired.push(chosen);
      state = this.env.result(state, chosen);
    }
    return repaired;
  }

  crossover(parentA, parentB, initialState = null) {
    if (initialState !== null && this.config.lethalMode === "resample") {
      for (let t = 0; t < 10; t++) {
        const [ca, cb] = this._rawCrossover(parentA, parentB);
        if (
          !this.env.executeSequence(initialState, ca).isLethal &&
          !this.env.executeSequence(initialState, cb).isLethal
        ) {
          return [ca, cb];
        }
      }
      const [ca, cb] = this._rawCrossover(parentA, parentB);
      return [
        this.env.executeSequence(initialState, ca).isLethal ? this._repairSequence(initialState, ca) : ca,
        this.env.executeSequence(initialState, cb).isLethal ? this._repairSequence(initialState, cb) : cb,
      ];
    }
    const [ca, cb] = this._rawCrossover(parentA, parentB);
    if (initialState !== null && this.config.lethalMode === "repair") {
      return [this._repairSequence(initialState, ca), this._repairSequence(initialState, cb)];
    }
    return [ca, cb];
  }

  _rawMutate(sequence) {
    const seq = sequence.slice();
    const n = seq.length;
    if (n === 0) return seq;
    const mtype = this.config.mutationType.toLowerCase();
    if (mtype === "point") {
      const idx = this.rng.randRange(n);
      const alts = this._allActions.filter((a) => !a.equals(seq[idx]));
      if (alts.length > 0) seq[idx] = this.rng.choice(alts);
    } else if (mtype === "swap") {
      if (n >= 2) {
        const [i, j] = this.rng.sample(Array.from({ length: n }, (_, k) => k), 2);
        [seq[i], seq[j]] = [seq[j], seq[i]];
      }
    } else if (mtype === "reverse") {
      if (n >= 2) {
        const [i, j] = this.rng.sample(Array.from({ length: n }, (_, k) => k), 2).sort((a, b) => a - b);
        const sub = seq.slice(i, j + 1).reverse();
        seq.splice(i, j - i + 1, ...sub);
      }
    } else {
      throw new Error(`Unknown mutation type: ${this.config.mutationType}`);
    }
    return seq;
  }

  mutate(sequence, initialState = null, force = false) {
    const seq = sequence.slice();
    if (seq.length === 0 || (!force && this.rng.random() > this.config.mutationRate)) {
      return seq;
    }
    const mode = this.config.lethalMode;
    if (initialState === null || mode === "zero_fitness") {
      return this._rawMutate(seq);
    }
    if (mode === "repair") {
      return this._repairSequence(initialState, this._rawMutate(seq));
    }
    for (let t = 0; t < 12; t++) {
      const candidate = this._rawMutate(seq);
      if (!this.env.executeSequence(initialState, candidate).isLethal) return candidate;
    }
    return this._repairSequence(initialState, this._rawMutate(seq));
  }

  solve(initialState) {
    return this._runSync(initialState);
  }

  _runSync(initialState) {
    const t0 = nowMs();
    this.rng = new SeededRNG(this.config.seed);
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - t0;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }

    let population = this.generatePopulation(initialState);
    let bestEverFitness = -Infinity;
    let bestEverSeq = [];
    let bestEverRes = null;
    const history = [];
    let gensSinceImp = 0;
    let firstSolvedGen = null;

    for (let gen = 0; gen < this.config.numGenerations; gen++) {
      const evaluated = population.map((seq) => this.fitness(initialState, seq));
      metrics.nodesExpanded += evaluated.length;

      let genBestIdx = 0;
      let sumFitness = 0;
      let minConf = Infinity;
      let lethalCount = 0;

      for (let i = 0; i < evaluated.length; i++) {
        const r = evaluated[i];
        sumFitness += r.fitness;
        if (r.fitness > evaluated[genBestIdx].fitness) genBestIdx = i;
        if (r.evaluation.minConflictAlongPath < minConf) minConf = r.evaluation.minConflictAlongPath;
        if (r.evaluation.isLethal) lethalCount++;
      }

      const genBestFit = evaluated[genBestIdx].fitness;
      const genBestEval = evaluated[genBestIdx].evaluation;

      if (genBestFit > bestEverFitness) {
        bestEverFitness = genBestFit;
        bestEverSeq = population[genBestIdx].slice();
        bestEverRes = evaluated[genBestIdx];
        gensSinceImp = 0;
      } else {
        gensSinceImp++;
      }
      if (firstSolvedGen === null && bestEverRes && bestEverRes.evaluation.solved) {
        firstSolvedGen = gen;
      }

      history.push({
        generation: gen,
        best_fitness: Number(genBestFit.toFixed(2)),
        mean_fitness: Number((sumFitness / evaluated.length).toFixed(2)),
        min_conflict: minConf,
        best_path_cost: genBestEval.pathCost,
        best_solved: genBestEval.solved,
        lethal_count: lethalCount,
      });

      if (bestEverRes && bestEverRes.evaluation.solved && gensSinceImp >= this.config.stagnationPatience) {
        break;
      }

      const sortedIdx = evaluated
        .map((r, i) => ({ f: r.fitness, i }))
        .sort((a, b) => b.f - a.f)
        .slice(0, this.config.elitismCount);
      const nextGen = sortedIdx.map((x) => population[x.i].slice());

      const pool = this.select(initialState, population, evaluated);
      const pairs = GeneticAlgorithmSolver.pairMatingPool(pool);
      for (const [pa, pb] of pairs) {
        let [ca, cb] = this.crossover(pa, pb, initialState);
        ca = this.mutate(ca, initialState);
        cb = this.mutate(cb, initialState);
        nextGen.push(ca);
        if (nextGen.length < this.config.populationSize) nextGen.push(cb);
      }
      population = nextGen.slice(0, this.config.populationSize);
    }

    metrics.elapsedMs = nowMs() - t0;
    metrics.extra = {
      generations_run: history.length,
      first_solved_gen: firstSolvedGen,
      best_fitness: Number(bestEverFitness.toFixed(2)),
    };

    if (bestEverRes && bestEverRes.evaluation.solved) {
      const detail = this.env.executeSequence(initialState, bestEverSeq, null, true);
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: detail.finalState, actions: detail.executedActions,
        pathCost: detail.pathCost, metrics, heuristicName: this.config.fitnessConfig.heuristicName, history,
      });
    }

    return new SearchResult({
      algorithm: this.name, category: this.category, status: "not_found", solved: false,
      initialState, finalState: bestEverRes ? bestEverRes.evaluation.finalState : initialState,
      actions: [], pathCost: bestEverRes ? bestEverRes.evaluation.pathCost : 0,
      metrics, heuristicName: this.config.fitnessConfig.heuristicName, history,
    });
  }

  async solveAsync(initialState, { signal = null, onProgress = null } = {}) {
    const t0 = nowMs();
    this.rng = new SeededRNG(this.config.seed);
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - t0;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }

    let population = this.generatePopulation(initialState);
    let bestEverFitness = -Infinity;
    let bestEverSeq = [];
    let bestEverRes = null;
    const history = [];
    let gensSinceImp = 0;
    let firstSolvedGen = null;

    for (let gen = 0; gen < this.config.numGenerations; gen++) {
      if (signal?.aborted) {
        metrics.elapsedMs = nowMs() - t0;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "terminated", solved: false,
          initialState, finalState: initialState, actions: [], pathCost: 0, metrics, history,
        });
      }

      const evaluated = population.map((seq) => this.fitness(initialState, seq));
      metrics.nodesExpanded += evaluated.length;

      let genBestIdx = 0;
      let sumFitness = 0;
      let minConf = Infinity;
      let lethalCount = 0;

      for (let i = 0; i < evaluated.length; i++) {
        const r = evaluated[i];
        sumFitness += r.fitness;
        if (r.fitness > evaluated[genBestIdx].fitness) genBestIdx = i;
        if (r.evaluation.minConflictAlongPath < minConf) minConf = r.evaluation.minConflictAlongPath;
        if (r.evaluation.isLethal) lethalCount++;
      }

      const genBestFit = evaluated[genBestIdx].fitness;
      const genBestEval = evaluated[genBestIdx].evaluation;

      if (genBestFit > bestEverFitness) {
        bestEverFitness = genBestFit;
        bestEverSeq = population[genBestIdx].slice();
        bestEverRes = evaluated[genBestIdx];
        gensSinceImp = 0;
      } else {
        gensSinceImp++;
      }
      if (firstSolvedGen === null && bestEverRes && bestEverRes.evaluation.solved) {
        firstSolvedGen = gen;
      }

      history.push({
        generation: gen,
        best_fitness: Number(genBestFit.toFixed(2)),
        mean_fitness: Number((sumFitness / evaluated.length).toFixed(2)),
        min_conflict: minConf,
        best_path_cost: genBestEval.pathCost,
        best_solved: genBestEval.solved,
        lethal_count: lethalCount,
      });

      if (gen % 4 === 0) {
        if (onProgress) onProgress({ generation: gen, nodesExpanded: metrics.nodesExpanded, minConflict: minConf });
        await yieldUI();
      }

      if (bestEverRes && bestEverRes.evaluation.solved && gensSinceImp >= this.config.stagnationPatience) {
        break;
      }

      const sortedIdx = evaluated
        .map((r, i) => ({ f: r.fitness, i }))
        .sort((a, b) => b.f - a.f)
        .slice(0, this.config.elitismCount);
      const nextGen = sortedIdx.map((x) => population[x.i].slice());

      const pool = this.select(initialState, population, evaluated);
      const pairs = GeneticAlgorithmSolver.pairMatingPool(pool);
      for (const [pa, pb] of pairs) {
        let [ca, cb] = this.crossover(pa, pb, initialState);
        ca = this.mutate(ca, initialState);
        cb = this.mutate(cb, initialState);
        nextGen.push(ca);
        if (nextGen.length < this.config.populationSize) nextGen.push(cb);
      }
      population = nextGen.slice(0, this.config.populationSize);
    }

    metrics.elapsedMs = nowMs() - t0;
    metrics.extra = {
      generations_run: history.length,
      first_solved_gen: firstSolvedGen,
      best_fitness: Number(bestEverFitness.toFixed(2)),
    };

    if (bestEverRes && bestEverRes.evaluation.solved) {
      const detail = this.env.executeSequence(initialState, bestEverSeq, null, true);
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: detail.finalState, actions: detail.executedActions,
        pathCost: detail.pathCost, metrics, heuristicName: this.config.fitnessConfig.heuristicName, history,
      });
    }

    return new SearchResult({
      algorithm: this.name, category: this.category, status: "not_found", solved: false,
      initialState, finalState: bestEverRes ? bestEverRes.evaluation.finalState : initialState,
      actions: [], pathCost: bestEverRes ? bestEverRes.evaluation.pathCost : 0,
      metrics, heuristicName: this.config.fitnessConfig.heuristicName, history,
    });
  }
}
