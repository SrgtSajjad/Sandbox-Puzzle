import { SandAction } from "../core/sandbox.js";

/**
 * Interactive 2D Two-Column Sand-Door Apparatus renderer.
 * Displays animated half/full sand levels, open/closed trapdoors, side gates,
 * bottom collection bucket, and optional cost/sand overlays.
 */
export class Board2D {
  constructor(container, { env, onAction = null } = {}) {
    this.container = container;
    this.env = env;
    this.onAction = onAction;
    this.showOverlays = false;
    this.initialTotal = 1;
    this._buildDOM();
  }

  setEnvironment(env) {
    this.env = env;
    this._buildDOM();
  }

  setInitialTotal(total) {
    this.initialTotal = Math.max(1, total);
  }

  setOverlaysVisible(visible) {
    this.showOverlays = Boolean(visible);
    if (this.wrapperEl) {
      this.wrapperEl.classList.toggle("hide-overlays", !this.showOverlays);
    }
  }

  _buildDOM() {
    this.container.innerHTML = "";
    this.wrapperEl = document.createElement("div");
    this.wrapperEl.className = `tower-2d-wrap ${this.showOverlays ? "" : "hide-overlays"}`;

    this.boxEls = [];
    this.downDoorEls = [];
    this.sideGateEls = [];

    for (let r = 0; r < this.env.rows; r++) {
      const displayRow = this.env.rows - r;
      const rowEl = document.createElement("div");
      rowEl.className = "tower-row-2d";

      const lbl = document.createElement("div");
      lbl.className = "row-label-2d mono";
      lbl.textContent = `R${displayRow}`;
      rowEl.appendChild(lbl);

      // Left Box + Vertical Trapdoor
      rowEl.appendChild(this._makeBoxCol(2 * r));

      // Horizontal Side Gate
      const sideBtn = document.createElement("button");
      sideBtn.type = "button";
      sideBtn.className = "sidegate-btn-2d";
      sideBtn.textContent = "↔";
      sideBtn.addEventListener("click", () => {
        if (sideBtn.classList.contains("is-legal") && this.onAction) {
          this.onAction(new SandAction("side", r));
        }
      });
      this.sideGateEls.push(sideBtn);
      rowEl.appendChild(sideBtn);

      // Right Box + Vertical Trapdoor
      rowEl.appendChild(this._makeBoxCol(2 * r + 1));

      this.wrapperEl.appendChild(rowEl);
    }

    // Bottom Shared Collection Bucket
    this.bucketEl = document.createElement("div");
    this.bucketEl.className = "bucket-2d";
    this.bucketFillEl = document.createElement("div");
    this.bucketFillEl.className = "bucket-fill-2d";
    this.bucketFillEl.style.height = "0%";
    this.bucketLabelEl = document.createElement("div");
    this.bucketLabelEl.className = "bucket-label-2d mono";
    this.bucketLabelEl.textContent = "Bucket: 0";
    this.bucketEl.append(this.bucketFillEl, this.bucketLabelEl);
    this.wrapperEl.appendChild(this.bucketEl);

    this.container.appendChild(this.wrapperEl);
  }

  _makeBoxCol(idx) {
    const col = document.createElement("div");
    col.className = "box-cell-2d";

    const box = document.createElement("div");
    box.className = "sand-box-2d";
    box.dataset.amount = "0";
    const fill = document.createElement("div");
    fill.className = "sand-fill-2d";
    const overlay = document.createElement("span");
    overlay.className = "box-overlay-2d mono";
    box.append(fill, overlay);

    const doorBtn = document.createElement("button");
    doorBtn.type = "button";
    doorBtn.className = "trapdoor-btn-2d mono";
    doorBtn.addEventListener("click", () => {
      if (doorBtn.classList.contains("is-legal") && this.onAction) {
        this.onAction(new SandAction("down", idx));
      }
    });

    this.boxEls[idx] = { box, overlay };
    this.downDoorEls[idx] = doorBtn;
    col.append(box, doorBtn);
    return col;
  }

  render(state) {
    if (state.boxes.length !== 2 * this.env.rows) {
      this._buildDOM();
    }
    const legal = this.env.validActions(state);
    const legalCodes = new Set(legal.map((a) => a.code()));

    for (let idx = 0; idx < state.boxes.length; idx++) {
      const amount = state.boxes[idx];
      const { box, overlay } = this.boxEls[idx];
      box.dataset.amount = String(amount);
      overlay.textContent = `${amount}/2`;

      const doorBtn = this.downDoorEls[idx];
      const isOpen = Boolean(state.opened & (1 << idx));
      const act = new SandAction("down", idx);
      const isLegal = legalCodes.has(act.code());

      doorBtn.classList.toggle("is-open", isOpen);
      doorBtn.classList.toggle("is-legal", isLegal);
      doorBtn.disabled = !isLegal;

      if (isOpen) {
        doorBtn.innerHTML = `<span>OPEN</span>`;
        doorBtn.title = `Vertical door D${idx} is open`;
      } else if (isLegal) {
        const nextState = this.env.result(state, act);
        const cost = this.env.stepCost(state, act, nextState);
        doorBtn.innerHTML = `<span>↓</span><span class="door-cost-tag">(${cost})</span>`;
        doorBtn.title = `${act.describe(this.env.rows)} — Cost: ${cost}`;
      } else {
        doorBtn.innerHTML = `<span>—</span>`;
        doorBtn.title = "Closed (empty box)";
      }
    }

    for (let r = 0; r < this.env.rows; r++) {
      const sideBtn = this.sideGateEls[r];
      const act = new SandAction("side", r);
      const isLegal = legalCodes.has(act.code());
      sideBtn.classList.toggle("is-legal", isLegal);
      sideBtn.disabled = !isLegal;
      sideBtn.title = isLegal ? `${act.describe(this.env.rows)} — Cost: 1` : "Side gate locked";
    }

    const drained = Math.max(0, this.initialTotal - state.totalSand);
    const pct = Math.min(100, Math.round((drained / this.initialTotal) * 100));
    this.bucketFillEl.style.height = `${pct}%`;
    this.bucketLabelEl.textContent = `Bucket: ${drained} / ${this.initialTotal} units (${pct}%)`;
  }
}
