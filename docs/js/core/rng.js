/**
 * Deterministic Mulberry32 PRNG for reproducible JS scrambles, GA runs, and stochastic search.
 */
export class SeededRNG {
  constructor(seed = 42) {
    this.state = (Number(seed) >>> 0) || 1;
  }

  random() {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  randInt(min, max) {
    return min + Math.floor(this.random() * (max - min + 1));
  }

  randRange(n) {
    return Math.floor(this.random() * n);
  }

  choice(arr) {
    return arr[this.randRange(arr.length)];
  }

  choices(arr, weights, k) {
    const cum = [];
    let total = 0;
    for (let i = 0; i < weights.length; i++) {
      total += weights[i];
      cum.push(total);
    }
    const out = [];
    for (let j = 0; j < k; j++) {
      const r = this.random() * total;
      let picked = arr[arr.length - 1];
      for (let i = 0; i < cum.length; i++) {
        if (r <= cum[i]) {
          picked = arr[i];
          break;
        }
      }
      out.push(picked);
    }
    return out;
  }

  sample(arr, k) {
    const copy = arr.slice();
    const count = Math.min(k, copy.length);
    for (let i = 0; i < count; i++) {
      const j = i + this.randRange(copy.length - i);
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy.slice(0, count);
  }

  shuffle(arr) {
    const copy = arr.slice();
    for (let i = copy.length - 1; i > 0; i--) {
      const j = this.randRange(i + 1);
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }
}
