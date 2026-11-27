import { SeededRNG } from "./rng.js";

export const DIFFICULTY_PRESETS = {
  easy: {
    label: "Easy (Light Fill)",
    boxes: [0, 0, 0, 0, 1, 0, 0, 2, 0, 0],
    rows: 5,
  },
  medium: {
    label: "Medium (Moderate Fill)",
    boxes: [2, 0, 1, 1, 0, 2, 0, 0, 1, 0],
    rows: 5,
  },
  hard: {
    label: "Hard (Heavy Fill)",
    boxes: [2, 2, 1, 2, 2, 1, 0, 2, 1, 2],
    rows: 5,
  },
  classic_funnel: {
    label: "Classic Funnel (Side Gates)",
    boxes: [2, 0, 0, 2, 2, 0, 0, 2, 2, 0],
    rows: 5,
  },
};

export class SandState {
  constructor({ boxes, opened = 0 }) {
    this.boxes = Object.freeze(Array.from(boxes, Number));
    this.opened = Number(opened) | 0;
    this._key = `${this.boxes.join(",")}|${this.opened}`;
    Object.freeze(this);
  }

  get totalSand() {
    let s = 0;
    for (let i = 0; i < this.boxes.length; i++) s += this.boxes[i];
    return s;
  }

  get nonemptyCount() {
    let c = 0;
    for (let i = 0; i < this.boxes.length; i++) if (this.boxes[i] > 0) c++;
    return c;
  }

  get isEmpty() {
    for (let i = 0; i < this.boxes.length; i++) if (this.boxes[i] !== 0) return false;
    return true;
  }

  equals(other) {
    return Boolean(other && this._key === other._key);
  }

  hash() {
    return this._key;
  }

  toJSON() {
    return { boxes: Array.from(this.boxes), opened: this.opened };
  }

  static fromJSON(d) {
    return new SandState({ boxes: d.boxes, opened: d.opened || 0 });
  }
}

export class SandAction {
  constructor(kind, index) {
    this.kind = kind; // "down" | "side"
    this.index = Number(index);
    Object.freeze(this);
  }

  code() {
    return `${this.kind === "down" ? "D" : "S"}${this.index}`;
  }

  equals(other) {
    return Boolean(other && this.kind === other.kind && this.index === other.index);
  }

  static fromCode(code) {
    const kind = code[0] === "D" ? "down" : "side";
    return new SandAction(kind, Number(code.slice(1)));
  }

  describe(rows) {
    if (this.kind === "side") {
      const displayRow = rows - this.index;
      return `Side gate Row ${displayRow} (equalise)`;
    }
    const col = this.index % 2 === 0 ? "Left" : "Right";
    const storageRow = Math.floor(this.index / 2);
    const displayRow = rows - storageRow;
    const belowRow = storageRow + 1;
    const target = belowRow >= rows ? "Bucket" : `Row ${rows - belowRow} ${col}`;
    return `Door Row ${displayRow} ${col} → ${target}`;
  }
}

export function actionUniverse(rows) {
  const actions = [];
  for (let i = 0; i < 2 * rows; i++) actions.push(new SandAction("down", i));
  for (let r = 0; r < rows; r++) actions.push(new SandAction("side", r));
  return actions;
}

export class SandboxEnvironment {
  constructor(rows = 5) {
    if (!Number.isInteger(rows) || rows < 1) {
      throw new Error("rows must be a positive integer.");
    }
    this.rows = rows;
  }

  _hasUpstreamSupply(index, boxes, opened) {
    let above = index - 2;
    while (above >= 0 && (opened & (1 << above))) {
      if (boxes[above] > 0) return true;
      above -= 2;
    }
    return false;
  }

  validate(state) {
    if (!(state instanceof SandState)) throw new Error("state must be a SandState.");
    const n = 2 * this.rows;
    if (state.boxes.length !== n) throw new Error(`boxes must have length ${n}.`);
    for (let i = 0; i < n; i++) {
      const b = state.boxes[i];
      if (b !== 0 && b !== 1 && b !== 2) throw new Error("Box amounts must be 0, 1, or 2.");
    }
    if (!Number.isInteger(state.opened) || state.opened < 0 || state.opened >= (1 << n)) {
      throw new Error("Invalid opened bitmask.");
    }
    for (let idx = 0; idx < n; idx++) {
      if (!(state.opened & (1 << idx))) continue;
      const below = idx + 2;
      const hasSupply = this._hasUpstreamSupply(idx, state.boxes, state.opened);
      if (state.boxes[idx] === 0 && !hasSupply) {
        throw new Error(`Empty open door at index ${idx} with no upstream supply.`);
      }
      if (below < n && state.boxes[idx] > 0 && state.boxes[below] < 2) {
        throw new Error(`Open door at ${idx} has sand but destination ${below} is not full.`);
      }
      if (below >= n && state.boxes[idx] > 0) {
        throw new Error(`Open bucket door at ${idx} must have an empty source box.`);
      }
    }
  }

  goalTest(state) {
    return state.isEmpty;
  }

  totalSand(state) {
    return state.totalSand;
  }

  bucketUnits(state, initialTotal) {
    return initialTotal - state.totalSand;
  }

  boxName(index) {
    const col = index % 2 === 0 ? "Left" : "Right";
    const displayRow = this.rows - Math.floor(index / 2);
    return `Row ${displayRow} ${col}`;
  }

  validActions(state) {
    const available = [];
    for (let row = this.rows - 1; row >= 0; row--) {
      for (const idx of [2 * row, 2 * row + 1]) {
        if (state.boxes[idx] > 0 && !(state.opened & (1 << idx))) {
          available.push(new SandAction("down", idx));
        }
      }
      const left = state.boxes[2 * row];
      const right = state.boxes[2 * row + 1];
      if ((left === 2 && right === 0) || (left === 0 && right === 2)) {
        available.push(new SandAction("side", row));
      }
    }
    return available;
  }

  isValidAction(state, action) {
    if (!action) return false;
    if (action.kind === "down") {
      return (
        action.index >= 0 &&
        action.index < 2 * this.rows &&
        state.boxes[action.index] > 0 &&
        !(state.opened & (1 << action.index))
      );
    }
    if (action.kind === "side") {
      if (action.index < 0 || action.index >= this.rows) return false;
      const l = state.boxes[2 * action.index];
      const r = state.boxes[2 * action.index + 1];
      return (l === 2 && r === 0) || (l === 0 && r === 2);
    }
    return false;
  }

  _settle(boxes, opened) {
    while (true) {
      let changed = false;
      for (let row = this.rows - 1; row >= 0; row--) {
        for (const idx of [2 * row, 2 * row + 1]) {
          const bit = 1 << idx;
          if (!(opened & bit)) continue;
          const below = idx + 2;
          if (below < boxes.length) {
            const moved = Math.min(boxes[idx], 2 - boxes[below]);
            if (moved > 0) {
              boxes[idx] -= moved;
              boxes[below] += moved;
              changed = true;
            }
          } else if (boxes[idx] > 0) {
            boxes[idx] = 0;
            changed = true;
          }
          if (boxes[idx] === 0 && !this._hasUpstreamSupply(idx, boxes, opened)) {
            opened &= ~bit;
            changed = true;
          }
        }
      }
      if (!changed) return opened;
    }
  }

  result(state, action) {
    this.validate(state);
    if (!this.isValidAction(state, action)) {
      throw new Error(`Illegal action: ${action?.code?.() ?? action}`);
    }
    const boxes = state.boxes.slice();
    let opened = state.opened;
    if (action.kind === "side") {
      const first = 2 * action.index;
      boxes[first] = 1;
      boxes[first + 1] = 1;
    } else {
      opened |= 1 << action.index;
    }
    opened = this._settle(boxes, opened);
    return new SandState({ boxes, opened });
  }

  stepCost(before, action, after) {
    if (action.kind === "side") return 1;
    return 1 + 2 * (before.boxes[action.index] + after.boxes[action.index]);
  }

  getPreset(name) {
    const preset = DIFFICULTY_PRESETS[name];
    if (!preset) throw new Error(`Unknown preset: ${name}`);
    if (preset.rows === this.rows) {
      return new SandState({ boxes: preset.boxes, opened: 0 });
    }
    // Adapt deterministically if rows != 5
    return this.generateRandomState(name === "easy" ? 101 : name === "medium" ? 202 : 303);
  }

  generateRandomState(seed = 42, minSand = 2, maxFillRatio = 0.75) {
    const rng = new SeededRNG(seed);
    const n = 2 * this.rows;
    const maxTotal = Math.floor(2 * n * maxFillRatio);
    while (true) {
      const boxes = rng.choices([0, 1, 2], [0.35, 0.25, 0.40], n);
      const total = boxes.reduce((a, b) => a + b, 0);
      if (total < minSand || total > maxTotal) continue;
      const state = new SandState({ boxes, opened: 0 });
      if (!this.goalTest(state)) return state;
    }
  }

  generateRandomStates(count = 100, baseSeed = 42) {
    const seen = new Set();
    const states = [];
    let seed = baseSeed;
    while (states.length < count) {
      const state = this.generateRandomState(seed);
      const key = state.boxes.join(",");
      if (!seen.has(key)) {
        seen.add(key);
        states.push(state);
      }
      seed++;
    }
    return states;
  }

  executeSequence(initialState, sequence, conflictFn = null, recordTrajectory = false) {
    const cfn =
      conflictFn ||
      ((s) => {
        let sum = 0;
        let cnt = 0;
        for (let i = 0; i < s.boxes.length; i++) {
          sum += s.boxes[i];
          if (s.boxes[i] > 0) cnt++;
        }
        return sum + cnt;
      });

    this.validate(initialState);
    let state = initialState;
    let cost = 0;
    let invalid = 0;
    let isLethal = false;
    const executed = [];
    const trajectory = recordTrajectory ? [state] : [];
    const conflicts = [cfn(state)];
    let minConflict = conflicts[0];

    for (const action of sequence) {
      if (this.goalTest(state)) break;
      if (!this.isValidAction(state, action)) {
        invalid++;
        isLethal = true;
        continue;
      }
      const before = state;
      state = this.result(state, action);
      cost += this.stepCost(before, action, state);
      executed.push(action);
      if (recordTrajectory) trajectory.push(state);
      const c = cfn(state);
      conflicts.push(c);
      if (c < minConflict) minConflict = c;
    }

    return {
      solved: this.goalTest(state),
      finalState: state,
      pathCost: cost,
      stepsExecuted: executed.length,
      invalidMoves: invalid,
      conflictNumber: cfn(state),
      minConflictAlongPath: minConflict,
      trajectory,
      executedActions: executed,
      conflictTrajectory: conflicts,
      isLethal,
    };
  }

  pathGoalTest(initialState, sequence) {
    return this.executeSequence(initialState, sequence).solved;
  }

  successfulPathTest(initialState, sequence) {
    return this.pathGoalTest(initialState, sequence);
  }
}
