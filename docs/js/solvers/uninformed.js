import { MinHeap, Node, SearchMetrics, SearchResult, Solver, nowMs } from "../core/solver_base.js";

function yieldUI() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export class BFSSolver extends Solver {
  constructor(env, { maxNodes = 60000, maxTimeMs = 3000 } = {}) {
    super(env);
    this.name = "BFS";
    this.category = "uninformed";
    this.maxNodes = maxNodes;
    this.maxTimeMs = maxTimeMs;
  }

  solve(initialState) {
    return this._runSync(initialState);
  }

  _runSync(initialState) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }
    const queue = [new Node({ state: initialState })];
    let head = 0;
    const visited = new Set([initialState.hash()]);
    metrics.nodesGenerated = 1;

    while (head < queue.length) {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const node = queue[head++];
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const key = childState.hash();
        if (visited.has(key)) continue;
        visited.add(key);
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1 });
        metrics.nodesGenerated++;
        if (this.env.goalTest(childState)) {
          const { actions } = child.reconstructPath();
          metrics.elapsedMs = nowMs() - start;
          return new SearchResult({
            algorithm: this.name, category: this.category, status: "solved", solved: true,
            initialState, finalState: childState, actions, pathCost: cost, metrics,
          });
        }
        queue.push(child);
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, queue.length - head);
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null, chunkSize = 1500, onProgress = null } = {}) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }
    const queue = [new Node({ state: initialState })];
    let head = 0;
    const visited = new Set([initialState.hash()]);
    metrics.nodesGenerated = 1;

    while (head < queue.length) {
      if (signal?.aborted) {
        metrics.elapsedMs = nowMs() - start;
        return this.notFoundResult(initialState, null, metrics, "terminated");
      }
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const node = queue[head++];
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const key = childState.hash();
        if (visited.has(key)) continue;
        visited.add(key);
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1 });
        metrics.nodesGenerated++;
        if (this.env.goalTest(childState)) {
          const { actions } = child.reconstructPath();
          metrics.elapsedMs = nowMs() - start;
          return new SearchResult({
            algorithm: this.name, category: this.category, status: "solved", solved: true,
            initialState, finalState: childState, actions, pathCost: cost, metrics,
          });
        }
        queue.push(child);
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, queue.length - head);
      if (metrics.nodesExpanded % chunkSize === 0) {
        if (onProgress) onProgress({ nodesExpanded: metrics.nodesExpanded });
        await yieldUI();
      }
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }
}

export class UCSSolver extends Solver {
  constructor(env, { maxNodes = 80000, maxTimeMs = 5000 } = {}) {
    super(env);
    this.name = "UCS";
    this.category = "uninformed";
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
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }
    let serial = 0;
    const heap = new MinHeap((a, b) => a.cost - b.cost || a.serial - b.serial);
    heap.push({ cost: 0, serial: serial++, node: new Node({ state: initialState }) });
    const bestCost = new Map([[initialState.hash(), 0]]);
    metrics.nodesGenerated = 1;

    while (heap.size > 0) {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const { cost, node } = heap.pop();
      const key = node.state.hash();
      if (cost !== bestCost.get(key)) continue;
      if (this.env.goalTest(node.state)) {
        const { actions } = node.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: node.state, actions, pathCost: cost, metrics,
        });
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const childCost = cost + this.env.stepCost(node.state, action, childState);
        const cKey = childState.hash();
        const prev = bestCost.get(cKey);
        if (prev !== undefined && childCost >= prev) continue;
        bestCost.set(cKey, childCost);
        const child = new Node({ state: childState, parent: node, action, pathCost: childCost, depth: node.depth + 1 });
        metrics.nodesGenerated++;
        heap.push({ cost: childCost, serial: serial++, node: child });
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, heap.size);
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null, chunkSize = 1500, onProgress = null } = {}) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }
    let serial = 0;
    const heap = new MinHeap((a, b) => a.cost - b.cost || a.serial - b.serial);
    heap.push({ cost: 0, serial: serial++, node: new Node({ state: initialState }) });
    const bestCost = new Map([[initialState.hash(), 0]]);
    metrics.nodesGenerated = 1;

    while (heap.size > 0) {
      if (signal?.aborted) {
        metrics.elapsedMs = nowMs() - start;
        return this.notFoundResult(initialState, null, metrics, "terminated");
      }
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const { cost, node } = heap.pop();
      const key = node.state.hash();
      if (cost !== bestCost.get(key)) continue;
      if (this.env.goalTest(node.state)) {
        const { actions } = node.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: node.state, actions, pathCost: cost, metrics,
        });
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const childCost = cost + this.env.stepCost(node.state, action, childState);
        const cKey = childState.hash();
        const prev = bestCost.get(cKey);
        if (prev !== undefined && childCost >= prev) continue;
        bestCost.set(cKey, childCost);
        const child = new Node({ state: childState, parent: node, action, pathCost: childCost, depth: node.depth + 1 });
        metrics.nodesGenerated++;
        heap.push({ cost: childCost, serial: serial++, node: child });
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, heap.size);
      if (metrics.nodesExpanded % chunkSize === 0) {
        if (onProgress) onProgress({ nodesExpanded: metrics.nodesExpanded });
        await yieldUI();
      }
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }
}

export class DFSSolver extends Solver {
  constructor(env, { maxNodes = 60000, maxTimeMs = 3000 } = {}) {
    super(env);
    this.name = "DFS";
    this.category = "uninformed";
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
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }
    const stack = [new Node({ state: initialState })];
    const visited = new Set([initialState.hash()]);
    metrics.nodesGenerated = 1;

    while (stack.length > 0) {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      const node = stack.pop();
      metrics.nodesExpanded++;
      const legal = this.env.validActions(node.state);
      for (let i = legal.length - 1; i >= 0; i--) {
        const action = legal[i];
        const childState = this.env.result(node.state, action);
        const key = childState.hash();
        if (visited.has(key)) continue;
        visited.add(key);
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1 });
        metrics.nodesGenerated++;
        if (this.env.goalTest(childState)) {
          const { actions } = child.reconstructPath();
          metrics.elapsedMs = nowMs() - start;
          return new SearchResult({
            algorithm: this.name, category: this.category, status: "solved", solved: true,
            initialState, finalState: childState, actions, pathCost: cost, metrics,
          });
        }
        stack.push(child);
      }
      metrics.maxFrontierSize = Math.max(metrics.maxFrontierSize, stack.length);
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null } = {}) {
    if (signal?.aborted) return this.notFoundResult(initialState, null, new SearchMetrics(), "terminated");
    await yieldUI();
    return this.solve(initialState);
  }
}

export class DLSSolver extends Solver {
  constructor(env, { maxDepth = 18, maxTimeMs = 3000 } = {}) {
    super(env);
    this.name = "DLS";
    this.category = "uninformed";
    this.maxDepth = maxDepth;
    this.maxTimeMs = maxTimeMs;
  }

  solve(initialState) {
    const start = nowMs();
    const metrics = new SearchMetrics({ nodesGenerated: 1 });
    let cutoff = false;

    const dls = (node, limit) => {
      if (nowMs() - start > this.maxTimeMs) return null;
      if (this.env.goalTest(node.state)) return node;
      if (limit === 0) {
        cutoff = true;
        return null;
      }
      metrics.nodesExpanded++;
      for (const action of this.env.validActions(node.state)) {
        const childState = this.env.result(node.state, action);
        const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
        const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1 });
        metrics.nodesGenerated++;
        const found = dls(child, limit - 1);
        if (found) return found;
      }
      return null;
    };

    const found = dls(new Node({ state: initialState }), this.maxDepth);
    metrics.elapsedMs = nowMs() - start;
    if (found) {
      const { actions } = found.reconstructPath();
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: found.state, actions, pathCost: found.pathCost, metrics,
      });
    }
    return this.notFoundResult(initialState, null, metrics, cutoff ? "limit" : "not_found");
  }

  async solveAsync(initialState, { signal = null } = {}) {
    if (signal?.aborted) return this.notFoundResult(initialState, null, new SearchMetrics(), "terminated");
    await yieldUI();
    return this.solve(initialState);
  }
}

export class IDDFSSolver extends Solver {
  constructor(env, { maxDepth = 30, maxNodes = 80000, maxTimeMs = 4000 } = {}) {
    super(env);
    this.name = "IDDFS";
    this.category = "uninformed";
    this.maxDepth = maxDepth;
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
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }

    for (let limit = 0; limit <= this.maxDepth; limit++) {
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      let cutoff = false;
      const path = new Set([initialState.hash()]);

      const visit = (node, remaining) => {
        if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) return null;
        if (this.env.goalTest(node.state)) return node;
        if (remaining === 0) {
          cutoff = true;
          return null;
        }
        metrics.nodesExpanded++;
        for (const action of this.env.validActions(node.state)) {
          const childState = this.env.result(node.state, action);
          const key = childState.hash();
          if (path.has(key)) continue;
          const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
          const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1 });
          metrics.nodesGenerated++;
          path.add(key);
          const found = visit(child, remaining - 1);
          path.delete(key);
          if (found) return found;
        }
        return null;
      };

      const found = visit(new Node({ state: initialState }), limit);
      if (found) {
        const { actions } = found.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: found.state, actions, pathCost: found.pathCost, metrics,
        });
      }
      if (!cutoff) break;
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }

  async solveAsync(initialState, { signal = null, onProgress = null } = {}) {
    const start = nowMs();
    const metrics = new SearchMetrics();
    if (this.env.goalTest(initialState)) {
      metrics.elapsedMs = nowMs() - start;
      return new SearchResult({
        algorithm: this.name, category: this.category, status: "solved", solved: true,
        initialState, finalState: initialState, actions: [], pathCost: 0, metrics,
      });
    }

    for (let limit = 0; limit <= this.maxDepth; limit++) {
      if (signal?.aborted) {
        metrics.elapsedMs = nowMs() - start;
        return this.notFoundResult(initialState, null, metrics, "terminated");
      }
      if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) break;
      let cutoff = false;
      const path = new Set([initialState.hash()]);

      const visit = (node, remaining) => {
        if (nowMs() - start > this.maxTimeMs || metrics.nodesExpanded >= this.maxNodes) return null;
        if (this.env.goalTest(node.state)) return node;
        if (remaining === 0) {
          cutoff = true;
          return null;
        }
        metrics.nodesExpanded++;
        for (const action of this.env.validActions(node.state)) {
          const childState = this.env.result(node.state, action);
          const key = childState.hash();
          if (path.has(key)) continue;
          const cost = node.pathCost + this.env.stepCost(node.state, action, childState);
          const child = new Node({ state: childState, parent: node, action, pathCost: cost, depth: node.depth + 1 });
          metrics.nodesGenerated++;
          path.add(key);
          const found = visit(child, remaining - 1);
          path.delete(key);
          if (found) return found;
        }
        return null;
      };

      const found = visit(new Node({ state: initialState }), limit);
      if (onProgress) onProgress({ nodesExpanded: metrics.nodesExpanded, depth: limit });
      await yieldUI();
      if (found) {
        const { actions } = found.reconstructPath();
        metrics.elapsedMs = nowMs() - start;
        return new SearchResult({
          algorithm: this.name, category: this.category, status: "solved", solved: true,
          initialState, finalState: found.state, actions, pathCost: found.pathCost, metrics,
        });
      }
      if (!cutoff) break;
    }
    metrics.elapsedMs = nowMs() - start;
    return this.notFoundResult(initialState, null, metrics, "limit");
  }
}
