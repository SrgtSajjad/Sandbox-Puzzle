export function nowMs() {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

export class Node {
  constructor({
    state,
    parent = null,
    action = null,
    pathCost = 0,
    depth = 0,
    fScore = 0,
    hScore = 0,
  }) {
    this.state = state;
    this.parent = parent;
    this.action = action;
    this.pathCost = pathCost;
    this.depth = depth;
    this.fScore = fScore;
    this.hScore = hScore;
  }

  reconstructPath() {
    const actions = [];
    const states = [];
    let curr = this;
    while (curr !== null) {
      states.push(curr.state);
      if (curr.action !== null) actions.push(curr.action);
      curr = curr.parent;
    }
    actions.reverse();
    states.reverse();
    return { actions, states };
  }
}

export class SearchMetrics {
  constructor({
    nodesExpanded = 0,
    nodesGenerated = 0,
    maxFrontierSize = 0,
    elapsedMs = 0,
    extra = {},
  } = {}) {
    this.nodesExpanded = nodesExpanded;
    this.nodesGenerated = nodesGenerated;
    this.maxFrontierSize = maxFrontierSize;
    this.elapsedMs = elapsedMs;
    this.extra = extra;
  }
}

export class SearchResult {
  constructor({
    algorithm,
    category,
    status,
    solved,
    initialState,
    finalState,
    actions,
    pathCost,
    metrics,
    heuristicName = null,
    history = [],
  }) {
    this.algorithm = algorithm;
    this.category = category;
    this.status = status;
    this.solved = solved;
    this.initialState = initialState;
    this.finalState = finalState;
    this.actions = actions;
    this.pathCost = pathCost;
    this.metrics = metrics;
    this.heuristicName = heuristicName;
    this.history = history;
  }

  toJSON() {
    return {
      algorithm: this.algorithm,
      category: this.category,
      status: this.status,
      solved: this.solved,
      initial_boxes: Array.from(this.initialState.boxes),
      final_boxes: Array.from(this.finalState.boxes),
      actions: this.actions.map((a) => a.code()),
      path_cost: this.pathCost,
      heuristic_name: this.heuristicName,
      metrics: {
        nodes_expanded: this.metrics.nodesExpanded,
        nodes_generated: this.metrics.nodesGenerated,
        max_frontier_size: this.metrics.maxFrontierSize,
        elapsed_ms: Number(this.metrics.elapsedMs.toFixed(3)),
        extra: this.metrics.extra,
      },
      history: this.history,
    };
  }
}

export class Solver {
  constructor(environment) {
    this.env = environment;
    this.name = "BaseSolver";
    this.category = "abstract";
  }

  notFoundResult(initialState, heuristicName = null, metrics = null, status = "not_found") {
    return new SearchResult({
      algorithm: this.name,
      category: this.category,
      status,
      solved: false,
      initialState,
      finalState: initialState,
      actions: [],
      pathCost: 0,
      metrics: metrics || new SearchMetrics(),
      heuristicName,
    });
  }
}

export class MinHeap {
  constructor(compareFn) {
    this.data = [];
    this.compare = compareFn;
  }

  get size() {
    return this.data.length;
  }

  peek() {
    return this.data[0];
  }

  push(item) {
    this.data.push(item);
    this._bubbleUp(this.data.length - 1);
  }

  pop() {
    const top = this.data[0];
    const last = this.data.pop();
    if (this.data.length > 0) {
      this.data[0] = last;
      this._sinkDown(0);
    }
    return top;
  }

  _bubbleUp(idx) {
    const item = this.data[idx];
    while (idx > 0) {
      const parentIdx = (idx - 1) >> 1;
      const parent = this.data[parentIdx];
      if (this.compare(item, parent) >= 0) break;
      this.data[idx] = parent;
      idx = parentIdx;
    }
    this.data[idx] = item;
  }

  _sinkDown(idx) {
    const len = this.data.length;
    while (true) {
      const left = (idx << 1) + 1;
      const right = left + 1;
      let smallest = idx;
      if (left < len && this.compare(this.data[left], this.data[smallest]) < 0) {
        smallest = left;
      }
      if (right < len && this.compare(this.data[right], this.data[smallest]) < 0) {
        smallest = right;
      }
      if (smallest === idx) break;
      const tmp = this.data[idx];
      this.data[idx] = this.data[smallest];
      this.data[smallest] = tmp;
      idx = smallest;
    }
  }
}
