# Admissible Heuristics & Conflict Metric Design

## 1. Conflict Number (`conflict_number`) for Evolutionary & Local Search

We define the composite Sandbox conflict metric:
$$\text{conflict\_number}(s) = \sum_{i=0}^{2R-1} b_i + \sum_{i=0}^{2R-1} \mathbb{I}[b_i > 0]$$

### Equivalence Proof
Since $b_i \ge 0$ and $\mathbb{I}[b_i > 0] \ge 0$ for all $i$:
$$\text{conflict\_number}(s) = 0 \iff \forall i,\ b_i = 0 \iff \text{goal\_test}(s) = \text{True}. \quad \blacksquare$$

Compared to $\sum b_i$ alone, adding the non-empty box count distinguishes states with identical total sand but higher fragmentation (e.g., `(1, 1)` scores `2 + 2 = 4` vs. `(2, 0)` scoring `2 + 1 = 3`), giving smoother fitness gradients during GA and Local Search.

---

## 2. Admissible Lower-Bound Heuristics for `A*` and `RBFS`

### 2.1 Minimum Cost Lower Bound per Vertical Door
Every legal vertical action `down(i)` requires $b_i(s) \ge 1$ prior to opening, while $b_i(s') \ge 0$ after settling. Therefore:
$$c(s, \text{down}(i), s') = 1 + 2\bigl(b_i(s) + b_i(s')\bigr) \ge 1 + 2(1 + 0) = 3.$$
Meanwhile, every `side(r)` action costs exactly $1$.

### 2.2 `cut_bound` (Row-Slice Relaxation)
**Relaxation:** Suppose sand only needs one open vertical door per horizontal row cut below the highest sand-bearing row.
- Scan top-to-bottom ($r = 0 \dots R-1$), tracking cumulative sand above cut $r$.
- Whenever cumulative sand $> 0$ and both vertical doors in row $r$ are currently closed (`(opened >> (2*r)) & 3 == 0`), at least one new vertical opening must occur at row $r$ in any valid completion.
- Multiplying by the minimum possible `down` cost ($3$) yields:
  $$h_{\text{cut}}(s) = 3 \times \text{closed\_sand\_cuts}(s) \le h^*(s).$$

### 2.3 `network_bound` (Dynamic Programming Flow Relaxation)
**Relaxation:** Relax exact sand quantities $\{0, 1, 2\}$ to boolean column occupancy $\{0, 1\}^2 \cong \{0, 1, 2, 3\}$ and solve the shortest-path DP from row $0$ to row $R-1$:
- At each row $r$, let $\text{src}_r \in \{0, 1, 2, 3\}$ denote which columns currently hold sand in row $r$.
- Given incoming column flow $\text{in} \in \{0, 1, 2, 3\}$, the required active columns are $\text{req} = \text{in} \lor \text{src}_r$.
- Transition choices:
  1. No side gate ($\text{side\_cost} = 0$, $\text{out} = \text{req}$).
  2. Use side gate ($\text{side\_cost} = 1$, $\text{out} \in \{1, 2, 3\}$ when $\text{req} \ne 0$).
- Newly opened vertical doors at row $r$ equal $\text{popcount}(\text{out} \land \neg \text{opened}_r)$, each costing at least $3$:
  $$\text{cost}_{\text{row}} = \text{side\_cost} + 3 \cdot \text{popcount}(\text{out} \land \neg \text{opened}_r).$$
- Because any valid Sandbox solution must route every non-empty box's sand to the bucket via a boolean-feasible set of vertical and side doors, and every real newly opened vertical door costs $\ge 3$ while every side door costs $1$:
  $$h_{\text{cut}}(s) \le h_{\text{net}}(s) \le h^*(s). \quad \blacksquare$$

Thus **`network_bound` strictly dominates `cut_bound` while remaining 100% admissible**, guaranteeing exact cost-optimal paths under `A*` and `RBFS`.
