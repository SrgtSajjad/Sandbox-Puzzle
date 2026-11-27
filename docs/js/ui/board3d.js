import { SandAction } from "../core/sandbox.js";

/**
 * Interactive 3D Rotatable Glass Sand-Door Tower & Bucket using pure CSS 3D.
 * Distinguishes short taps/clicks (< 5px drag) from orbit drags so 3D door
 * clicks work reliably across all camera angles without horizontal overflow.
 */
export class Board3D {
  constructor(container, { env, onAction = null } = {}) {
    this.container = container;
    this.env = env;
    this.onAction = onAction;
    this.initialTotal = 1;
    this.rotX = 14;
    this.rotY = -22;
    this.zoom = 1.0;

    this.isPointerDown = false;
    this.dragMoved = false;
    this.downX = 0;
    this.downY = 0;
    this.lastX = 0;
    this.lastY = 0;
    this.downActionTarget = null;

    this._buildDOM();
    this._attachOrbitHandlers();
  }

  setEnvironment(env) {
    this.env = env;
    this._buildDOM();
  }

  setInitialTotal(total) {
    this.initialTotal = Math.max(1, total);
  }

  _buildDOM() {
    this.container.innerHTML = "";
    this.stageEl = document.createElement("div");
    this.stageEl.className = "board-3d-stage";

    this.pivotEl = document.createElement("div");
    this.pivotEl.className = "board-3d-pivot";

    this.towerEl = document.createElement("div");
    this.towerEl.className = "tower-3d";

    this.sandCols = [];
    this.doorHits = [];
    this.sideHits = [];

    for (let r = 0; r < this.env.rows; r++) {
      const rowEl = document.createElement("div");
      rowEl.className = "row-3d";

      rowEl.appendChild(this._makeCell3D(2 * r));

      const sideHit = document.createElement("div");
      sideHit.className = "side-3d-hit";
      sideHit.textContent = "↔";
      sideHit.dataset.kind = "side";
      sideHit.dataset.index = String(r);
      this.sideHits[r] = sideHit;
      rowEl.appendChild(sideHit);

      rowEl.appendChild(this._makeCell3D(2 * r + 1));
      this.towerEl.appendChild(rowEl);
    }

    this.bucketEl = document.createElement("div");
    this.bucketEl.className = "bucket-3d";
    this.bucketFillEl = document.createElement("div");
    this.bucketFillEl.className = "bucket-3d-fill";
    this.bucketFillEl.style.height = "0%";
    this.bucketLabelEl = document.createElement("div");
    this.bucketLabelEl.className = "bucket-3d-label mono";
    this.bucketLabelEl.textContent = "Bucket: 0";
    this.bucketEl.append(this.bucketFillEl, this.bucketLabelEl);

    this.pivotEl.append(this.towerEl, this.bucketEl);
    this.stageEl.appendChild(this.pivotEl);
    this.container.appendChild(this.stageEl);
    this._applyCamera();
  }

  _makeCell3D(idx) {
    const wrap = document.createElement("div");
    wrap.className = "cell-3d-wrap";

    const glass = document.createElement("div");
    glass.className = "glass-box-3d";
    glass.innerHTML = `
      <div class="gface gface-front"></div>
      <div class="gface gface-back"></div>
      <div class="gface gface-left"></div>
      <div class="gface gface-right"></div>
    `;
    const sandCol = document.createElement("div");
    sandCol.className = "sand-col-3d";
    sandCol.style.height = "0%";
    glass.appendChild(sandCol);

    const doorHit = document.createElement("div");
    doorHit.className = "door-3d-hit mono";
    doorHit.dataset.kind = "down";
    doorHit.dataset.index = String(idx);
    doorHit.textContent = "—";

    this.sandCols[idx] = sandCol;
    this.doorHits[idx] = doorHit;
    wrap.append(glass, doorHit);
    return wrap;
  }

  _attachOrbitHandlers() {
    this.stageEl.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      this.isPointerDown = true;
      this.dragMoved = false;
      this.downX = e.clientX;
      this.downY = e.clientY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.downActionTarget = e.target.closest(".door-3d-hit, .side-3d-hit");
    });

    window.addEventListener("pointermove", (e) => {
      if (!this.isPointerDown) return;
      const totalDx = e.clientX - this.downX;
      const totalDy = e.clientY - this.downY;
      if (!this.dragMoved && Math.hypot(totalDx, totalDy) > 5) {
        this.dragMoved = true;
        this.stageEl.classList.add("is-orbiting");
      }
      if (!this.dragMoved) return;

      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.rotY += dx * 0.45;
      this.rotX = Math.max(-45, Math.min(55, this.rotX - dy * 0.35));
      this._applyCamera();
    });

    const endPointer = () => {
      if (!this.isPointerDown) return;
      const wasDrag = this.dragMoved;
      const target = this.downActionTarget;
      this.isPointerDown = false;
      this.dragMoved = false;
      this.downActionTarget = null;
      this.stageEl.classList.remove("is-orbiting");

      if (!wasDrag && target && target.classList.contains("is-legal") && this.onAction) {
        const kind = target.dataset.kind;
        const index = Number(target.dataset.index);
        this.onAction(new SandAction(kind, index));
      }
    };

    window.addEventListener("pointerup", endPointer);
    window.addEventListener("pointercancel", endPointer);

    this.stageEl.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom = Math.max(0.65, Math.min(1.4, this.zoom - e.deltaY * 0.0008));
        this._applyCamera();
      },
      { passive: false }
    );
  }

  setPreset(preset) {
    if (preset === "isometric") {
      this.rotX = 14;
      this.rotY = -24;
      this.zoom = 1.0;
    } else if (preset === "front") {
      this.rotX = 0;
      this.rotY = 0;
      this.zoom = 1.04;
    } else if (preset === "low") {
      this.rotX = 34;
      this.rotY = 26;
      this.zoom = 1.02;
    }
    this._applyCamera();
  }

  adjustZoom(delta) {
    this.zoom = Math.max(0.65, Math.min(1.4, this.zoom + delta));
    this._applyCamera();
  }

  _applyCamera() {
    const scaleFactor = this.env.rows > 5 ? 5 / this.env.rows : 1;
    const z = this.zoom * scaleFactor;
    this.pivotEl.style.transform = `scale3d(${z}, ${z}, ${z}) rotateX(${this.rotX}deg) rotateY(${this.rotY}deg)`;
  }

  render(state) {
    if (state.boxes.length !== 2 * this.env.rows) {
      this._buildDOM();
    }
    const legalCodes = new Set(this.env.validActions(state).map((a) => a.code()));

    for (let idx = 0; idx < state.boxes.length; idx++) {
      const amount = state.boxes[idx];
      this.sandCols[idx].style.height = `${amount * 50}%`;

      const hit = this.doorHits[idx];
      const isOpen = Boolean(state.opened & (1 << idx));
      const isLegal = legalCodes.has(`D${idx}`);
      hit.classList.toggle("is-open", isOpen);
      hit.classList.toggle("is-legal", isLegal);
      hit.textContent = isOpen ? "OPEN" : isLegal ? "↓" : "—";
    }

    for (let r = 0; r < this.env.rows; r++) {
      const side = this.sideHits[r];
      const isLegal = legalCodes.has(`S${r}`);
      side.classList.toggle("is-legal", isLegal);
    }

    const drained = Math.max(0, this.initialTotal - state.totalSand);
    const pct = Math.min(100, Math.round((drained / this.initialTotal) * 100));
    this.bucketFillEl.style.height = `${pct}%`;
    this.bucketLabelEl.textContent = `Bucket: ${drained}/${this.initialTotal}`;
  }
}
