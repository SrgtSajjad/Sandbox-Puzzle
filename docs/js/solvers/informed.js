import { getHeuristic } from "../core/heuristics.js";
import { MinHeap, Node, SearchMetrics, SearchResult, Solver, nowMs } from "../core/solver_base.js";

function yieldUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export class GreedyBestFirstSolver extends Solver {
  constructor(env, { heuristic = "network_bound", maxNodes = 80000, maxTimeMs = 4000 } = {}) {
    super(env);
    this.name = "Greedy Best-First";
    this.category = "informed";
    this.heuristicName = heuristic;
    this.hFn = getHeuristic(heuristic);
    this.maxNodes = maxNodes;
    this.maxTimeMs = maxTimeMs;
  }

  solve(initialState) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics, heuristicName: this.heuristicName,
      });
    }
    let serial = 0;
    const heap = new MinHeap((a, b) => a.h - b.h || a.serial - b.serial);
    const h0 = this.hFn(this.env, initialState);
    heap.push({ h: h0, serial: serial++, node: new Node({ state: initialState, hScore: h0 }) });
    const visited = new Set([initialState.hash()]);
    metrics.nodesGenerated = 1;

    while (heap.size > 0) {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const { node } = heap.pop();
      if (this.env.goalTest(node.state)) {
        const { actions } = node.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: node.state, actions, pathCost: node.pathCost, metrics, heuristicName: this.heuristicName,
        });
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const key = childState.hash();
        if (visited.has(key)) continue;
        visited.add(key);
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const h = this.hFn(this.env, childState);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1, hScore: h });
        metrics.nodesGenerated++;
        heap.push({ h, serial: serial++, node: child });
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, heap.size);
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, this.heuristicName, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null, chunkSize = 1500, onProgress = null } = {}) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics, heuristicName: this.heuristicName,
      });
    }
    let serial = 0;
    const heap = new MinHeap((a, b) => a.h - b.h || a.serial - b.serial);
    const h0 = this.hFn(this.env, initialState);
    heap.push({ h: h0, serial: serial++, node: new Node({ state: initialState, hScore: h0 }) });
    const visited = new Set([initialState.hash()]);
    metrics.nodesGenerated = 1;

    while (heap.size > 0) {
      if (signal?.aborted) {
        metrics.elapsedMs = nowMs() - start;
        return this.notFoundResult(initialState, this.heuristicName, metrics, "terminated");
      }
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const { node } = heap.pop();
      if (this.env.goalTest(node.state)) {
        const { actions } = node.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: node.state, actions, pathCost: node.pathCost, metrics, heuristicName: this.heuristicName,
        });
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const key = childState.hash();
        if (visited.has(key)) continue;
        visited.add(key);
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const h = this.hFn(this.env, childState);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1, hScore: h });
        metrics.nodesGenerated++;
        heap.push({ h, serial: serial++, node: child });
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, heap.size);
      if (metrics.nodesExpanded % chunkSize === 0) {
        if (onProgress) onProgress({ nodesExpanded: metrics.nodesExpanded });
        await yieldUI();
      }
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, this.heuristicName, metrics, "limit");
  }
}

function canonicalKey(state) {
  const n = state.boxes.length;
  const mBoxes = new Array(n);
  let mOpened = 0;
  for (let i = 0; i < n; i++) {
    mBoxes[i] = state.boxes[i ^ 1];
    if (state.opened & (1 << i)) mOpened |= 1 << (i ^ 1);
  }
  const k1 = state.hash();
  const k2 = `${mBoxes.join(",")}|${mOpened}`;
  return k1 <= k2 ? k1 : k2;
}

export class AStarSolver extends Solver {
  constructor(env, { heuristic = "network_bound", weight = 1.0, maxNodes = 150000, maxTimeMs = 8000, useSymmetry = true } = {}) {
    super(env);
    this.weight = Number(weight);
    this.name = this.weight === 1.0 ? "A*" : `Weighted A* (w=${this.weight})`;
    this.category = "informed";
    this.heuristicName = heuristic;
    this.hFn = getHeuristic(heuristic);
    this.maxNodes = maxNodes;
    this.maxTimeMs = maxTimeMs;
    this.useSymmetry = useSymmetry && this.weight === 1.0;
  }

  _key(state) {
    return this.useSymmetry ? canonicalKey(state) : state.hash();
  }

  solve(initialState) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics, heuristicName: this.heuristicName,
      });
    }
    let serial = 0;
    const heap = new MinHeap((a, b) => a.f - b.f || b.g - a.g || a.serial - b.serial);
    const h0 = this.hFn(this.env, initialState);
    heap.push({ f: this.weight * h0, g: 0, serial: serial++, node: new Node({ state: initialState, hScore: h0, fScore: this.weight * h0 }) });
    const bestCost = new Map([[this._key(initialState), 0]]);
    metrics.nodesGenerated = 1;

    while (heap.size > 0) {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const { g, node } = heap.pop();
      const key = this._key(node.state);
      if (g !== bestCost.get(key)) continue;
      if (this.env.goalTest(node.state)) {
        const { actions } = node.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: node.state, actions, pathCost: g, metrics, heuristicName: this.heuristicName,
        });
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const childCost = g + this.env.stepCost(node.state, action, childState);
        const cKey = this._key(childState);
        const prev = bestCost.get(cKey);
        if (prev !== undefined && childCost >= prev) continue;
        bestCost.set(cKey, childCost);
        const h = this.hFn(this.env, childState);
        const f = childCost + this.weight * h;
        const child = new Node({ state: childState, parent: node, action, pathCost: childCost, depth: node.depth + 1, hScore: h, fScore: f });
        metrics.nodesGenerated++;
        heap.push({ f, g: childCost, serial: serial++, node: child });
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, heap.size);
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, this.heuristicName, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null, chunkSize = 1500, onProgress = null } = {}) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics, heuristicName: this.heuristicName,
      });
    }
    let serial = 0;
    const heap = new MinHeap((a, b) => a.f - b.f || b.g - a.g || a.serial - b.serial);
    const h0 = this.hFn(this.env, initialState);
    heap.push({ f: this.weight * h0, g: 0, serial: serial++, node: new Node({ state: initialState, hScore: h0, fScore: this.weight * h0 }) });
    const bestCost = new Map([[this._key(initialState), 0]]);
    metrics.nodesGenerated = 1;

    while (heap.size > 0) {
      if (signal?.aborted) {
        metrics.elapsedMs = nowMs() - start;
        return this.notFoundResult(initialState, this.heuristicName, metrics, "terminated");
      }
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const { g, node } = heap.pop();
      const key = this._key(node.state);
      if (g !== bestCost.get(key)) continue;
      if (this.env.goalTest(node.state)) {
        const { actions } = node.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: node.state, actions, pathCost: g, metrics, heuristicName: this.heuristicName,
        });
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const childCost = g + this.env.stepCost(node.state, action, childState);
        const cKey = this._key(childState);
        const prev = bestCost.get(cKey);
        if (prev !== undefined && childCost >= prev) continue;
        bestCost.set(cKey, childCost);
        const h = this.hFn(this.env, childState);
        const f = childCost + this.weight * h;
        const child = new Node({ state: childState, parent: node, action, pathCost: childCost, depth: node.depth + 1, hScore: h, fScore: f });
        metrics.nodesGenerated++;
        heap.push({ f, g: childCost, serial: serial++, node: child });
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, heap.size);
      if (metrics.nodesExpanded % chunkSize === 0) {
        if (onProgress) onProgress({ nodesExpanded: metrics.nodesExpanded });
        await yieldUI();
      }
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, this.heuristicName, metrics, "limit");
  }
}

export class WeightedAStarSolver extends AStarSolver {
  constructor(env, { heuristic = "network_bound", weight = 1.5, maxNodes = 150000, maxTimeMs = 8000 } = {}) {
    super(env, { heuristic, weight, maxNodes, maxTimeMs });
  }
}

export class RBFSSolver extends Solver {
  constructor(env, { heuristic = "network_bound", maxNodes = 120000, maxTimeMs = 6000 } = {}) {
    super(env);
    this.name = "RBFS";
    this.category = "informed";
    this.heuristicName = heuristic;
    this.hFn = getHeuristic(heuristic);
    this.maxNodes = maxNodes;
    this.maxTimeMs = maxTimeMs;
  }

  solve(initialState) {
    const start = nowMs();
    const metrics = new SearchMetrics({ nodesGenerated: 1 });
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics, heuristicName: this.heuristicName,
      });
    }

    const h0 = this.hFn(this.env, initialState);
    const root = new Node({ state: initialState, fScore: h0, hScore: h0 });
    const path = new Set([initialState.hash()]);

    const rbfs = (node, fLimit) => {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) {
        return { found: null, f: Infinity };
      }
      if (this.env.goalTest(node.state)) return { found: node, f: node.fScore };
      metrics.nodesExpanded++;

      const successors = [];
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        if (path.has(childState.hash())) continue;
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const h = this.hFn(this.env, childState);
        const f = Math.max(cost + h, node.fScore);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1, fScore: f, hScore: h });
        metrics.nodesGenerated++;
        successors.push(child);
      }
      if (successors.length === 0) return { found: null, f: Infinity };

      while (true) {
        if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) {
          return { found: null, f: Infinity };
        }
        successors.sort((a, b) => a.fScore - b.fScore);
        const best = successors[0];
        if (best.fScore > fLimit || best.fScore === Infinity) {
          return { found: null, f: best.fScore };
        }
        const alt = successors.length > 1 ? successors[1].fScore : Infinity;
        const key = best.state.hash();
        path.add(key);
        const res = rbfs(best, Math.min(fLimit, alt));
        path.delete(key);
        if (res.found) return res;
        best.fScore = res.f;
      }
    };

    const res = rbfs(root, Infinity);
    metrics.elapsedMs = nowMs() - start;
    if (res.found) {
      const { actions } = res.found.reconstructPath();
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: res.found.state, actions, pathCost: res.found.pathCost, metrics, heuristicName: this.heuristicName,
      });
    }
    return this.notFoundResult(initialState, this.heuristicName, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null } = {}) {
    if (signal?.aborted) return this.notFoundResult(initialState, this.heuristicName, new SearchMetrics(), "terminated");
    await yieldUI();
    return this.solve(initialState);
  }
}
