export class PlaybackController {
  constructor({ onStepChange = null, onStateChange = null } = {}) {
    this.onStepChange = onStepChange;
    this.onStateChange = onStateChange;
    this.states = [];
    this.actions = [];
    this.costs = [];
    this.stepIndex = 0;
    this.playing = false;
    this.intervalMs = 280;
    this._timerId = null;
  }

  load(env, initialState, actions) {
    this.stop(false);
    this.states = [initialState];
    this.actions = actions ? actions.slice() : [];
    this.costs = [0];
    let curr = initialState;
    let totalCost = 0;
    for (const act of this.actions) {
      const next = env.result(curr, act);
      totalCost += env.stepCost(curr, act, next);
      this.states.push(next);
      this.costs.push(totalCost);
      curr = next;
    }
    this.stepIndex = 0;
    this._emitStep();
  }

  setSpeed(ms) {
    this.intervalMs = Number(ms);
    if (this.playing) {
      this._pauseTimer();
      this._startTimer();
    }
  }

  play() {
    if (this.states.length <= 1) return;
    if (this.stepIndex >= this.states.length - 1) this.stepIndex = 0;
    this.playing = true;
    if (this.onStateChange) this.onStateChange(true);
    this._startTimer();
  }

  pause() {
    this.playing = false;
    this._pauseTimer();
    if (this.onStateChange) this.onStateChange(false);
  }

  toggle() {
    if (this.playing) this.pause();
    else this.play();
  }

  stop(emit = true) {
    this.pause();
    this.stepIndex = 0;
    if (emit) this._emitStep();
  }

  first() {
    this.pause();
    this.stepIndex = 0;
    this._emitStep();
  }

  last() {
    this.pause();
    this.stepIndex = Math.max(0, this.states.length - 1);
    this._emitStep();
  }

  next() {
    this.pause();
    if (this.stepIndex < this.states.length - 1) {
      this.stepIndex++;
      this._emitStep();
    }
  }

  prev() {
    this.pause();
    if (this.stepIndex > 0) {
      this.stepIndex--;
      this._emitStep();
    }
  }

  goTo(idx) {
    this.pause();
    this.stepIndex = Math.max(0, Math.min(this.states.length - 1, idx));
    this._emitStep();
  }

  _startTimer() {
    this._pauseTimer();
    this._timerId = setInterval(() => {
      if (this.stepIndex >= this.states.length - 1) {
        this.pause();
        return;
      }
      this.stepIndex++;
      this._emitStep();
    }, this.intervalMs);
  }

  _pauseTimer() {
    if (this._timerId !== null) {
      clearInterval(this._timerId);
      this._timerId = null;
    }
  }

  _emitStep() {
    if (this.onStepChange && this.states.length > 0) {
      this.onStepChange({
        stepIndex: this.stepIndex,
        totalSteps: Math.max(0, this.states.length - 1),
        state: this.states[this.stepIndex],
        cost: this.costs[this.stepIndex] || 0,
        lastAction: this.stepIndex > 0 ? this.actions[this.stepIndex - 1] : null,
        states: this.states,
        costs: this.costs,
        actions: this.actions,
      });
    }
  }
}
