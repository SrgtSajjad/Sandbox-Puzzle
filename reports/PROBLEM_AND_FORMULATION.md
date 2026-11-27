# Problem Formulation: Two-Column Sand-Door Puzzle (Step 1)

## 1. PEAS Task Environment

- **Performance Measure:** Minimize cumulative non-uniform transition cost (`step_cost`) required to drain all sand into the bottom collection bucket; in Genetic Algorithms, maximize piecewise fitness (goal completion followed by cost minimization).
- **Environment:** Deterministic, fully observable, discrete, static, sequential two-column apparatus of $R = 5$ rows ($2R = 10$ sand boxes) above a shared collection bucket.
- **Actuators:** Open a vertical trapdoor below box $i$ (`down(i)`) or open a horizontal side divider in row $r$ (`side(r)`).
- **Sensors:** Exact sand fill levels in $\{0, 1, 2\}$ half-box units per box and the vertical trapdoor bitmask `opened`.

---

## 2. Formal State Space & Settled Equilibrium

### 2.1 Board Geometry & Indexing
Boxes are stored top-to-bottom, left-then-right in an immutable tuple of length $2R$:
$$\text{index}(r, c) = 2r + c, \quad r \in \{0, \dots, R-1\},\ c \in \{0, 1\}$$
where $r = 0$ is the top row (displayed as **Row $R$**) and $r = R - 1$ is the bottom row (displayed as **Row 1**).

### 2.2 State Representation (`SandState`)
A state $s = (\mathbf{b}, M)$ consists of:
1. $\mathbf{b} = (b_0, b_1, \dots, b_{2R-1}) \in \{0, 1, 2\}^{2R}$ representing half-box sand units ($0 = \text{empty}$, $1 = \text{half-full}$, $2 = \text{full}$).
2. $M \in \{0, \dots, 2^{2R}-1\}$, an integer bitmask where bit $i$ is $1$ iff the vertical trapdoor below box $i$ is currently open.

Every legal state satisfies **settled equilibrium**:
1. No open door has sand above a non-full destination ($b_i > 0 \implies b_{i+2} = 2$ for $i < 2(R-1)$).
2. Bottom-row open doors must be empty ($b_i = 0$ for $i \ge 2(R-1)$ when bit $i$ is set).
3. An empty box $i$ remains open ($M_i = 1$) **if and only if** an unbroken chain of open vertical doors directly above box $i$ contains sand.

---

## 3. Actions, Settling Physics & Non-Uniform Costs

### 3.1 Action Space (`SandAction`)
There are $3R$ distinct actions ($15$ actions for $R = 5$):
1. `down(i)` ($0 \le i < 2R$): Opens the vertical trapdoor below box $i$. Legal iff $b_i > 0$ and $(M \gg i) \& 1 = 0$.
2. `side(r)` ($0 \le r < R$): Opens the horizontal divider between left and right boxes in row $r$. Legal iff $(b_{2r}, b_{2r+1}) \in \{(2, 0), (0, 2)\}$, equalizing both boxes to $(1, 1)$.

### 3.2 Settling Physics (`_settle`)
After applying an action, gravitational equilibrium is restored by sweeping **bottom-to-top** ($r = R-1 \dots 0$) until convergence:
- If vertical door $i$ is open and $i + 2 < 2R$, transfer $\Delta = \min(b_i, 2 - b_{i+2})$ half-units from box $i$ to box $i+2$.
- If $i \ge 2(R-1)$ (bottom row), drain $b_i$ completely into the collection bucket ($b_i \leftarrow 0$).
- If $b_i = 0$ and no consecutive chain of open doors above $i$ holds sand, close door $i$ ($M_i \leftarrow 0$).

### 3.3 Non-Uniform Step Cost (`step_cost`)
- `side(r)` has unit cost:
  $$c(s, \text{side}(r), s') = 1$$
- `down(i)` charges proportionally to the sand remaining before and after settling:
  $$c(s, \text{down}(i), s') = 1 + 2 \cdot \bigl(b_i(s) + b_i(s')\bigr)$$
  Since legality requires $b_i(s) \in \{1, 2\}$ and $b_i(s') \in \{0, 1, 2\}$, every `down` action satisfies $3 \le c \le 9$.

### 3.4 Goal Test
$$\text{goal\_test}(s) \iff \sum_{i=0}^{2R-1} b_i = 0$$
All initial states with $\sum b_i > 0$ are guaranteed solvable (worst-case: sequentially equalize or open every sand-bearing door top-to-bottom/bottom-to-top).
