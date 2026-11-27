# Seven-Step Darwinian Genetic Algorithm Design (`Sandbox-Puzzle`)

This document details every design decision across **Steps 1 through 7** of the Genetic Algorithm assignment for the **Two-Column Sand-Door Puzzle**.

---

## Step 1 — Sandbox Environment (`SandboxEnvironment`)
- **State (`SandState`):** Immutable `boxes` tuple of length $2R = 10$ with values in $\{0, 1, 2\}$ and integer `opened` bitmask of open vertical trapdoors, always maintained in settled equilibrium via `_settle()`.
- **Actions (`SandAction`):** `down(i)` ($0 \le i < 10$) and `side(r)` ($0 \le r < 5$), forming a discrete action universe of $3R = 15$ actions.
- **Non-Uniform Cost (`step_cost`):** `1` for `side(r)`; `1 + 2 * (source_before + source_after)` for `down(i)`.
- **Goal Test:** `sum(state.boxes) == 0`.
- **Random State Generator:** Deterministic seeded generator sampling diverse, non-goal, settled initial states (`opened = 0`, total sand $\in [2, 15]$).

---

## Step 2 — Fixed-Length Action-Sequence Representation
- Each chromosome is a fixed-length sequence $A = (a_1, a_2, \dots, a_L)$ of `SandAction` genes (default $L = 28$ for $R = 5$).
- **Early Goal Halting / Truncation:** During simulation from `initial_state` ($s_0$), actions are applied sequentially:
  $$s_t = \text{result}(s_{t-1}, a_t)$$
  As soon as `goal_test(s_t)` returns `True`, **execution terminates immediately** (`break`) and any trailing genes $(a_{t+1}, \dots, a_L)$ are ignored without incurring cost or invalid penalties.
- **Population Initialization (`generate_population`):** Samples $N$ (default `80`) valid sequences of length $L$ by selecting uniformly from `valid_actions(s_t)` at each step prior to goal, guaranteeing a diverse, non-lethal initial gene pool.

---

## Step 3 — `path_goal_test` (`successful_path_test`)
- Dedicated boolean function `env.path_goal_test(initial_state, sequence)` (aliased as `successful_path_test`).
- Simulates `sequence` starting from `initial_state` and returns `True` iff at least one state along the executed prefix satisfies `goal_test(s_t)`.

---

## Step 4 — `conflict_number` & Minimum-Along-Path Tracking
- **Metric:** $\text{conflict\_number}(s) = \sum b_i + \sum \mathbb{I}[b_i > 0]$, satisfying $\text{conflict\_number}(s) = 0 \iff \text{goal\_test}(s)$.
- **Trajectory Evaluation:** Always starting independently from `initial_state`, `execute_sequence` evaluates `conflict_number(s_t)` at $s_0$ and after every executed action $a_t$, recording:
  $$\text{min\_conflict\_along\_path}(A) = \min_{0 \le t \le T} \text{conflict\_number}(s_t).$$
- Tracking the *minimum* along the path rewards partial prefixes that drain most of the apparatus even if a later gene makes a suboptimal or blocked move.

---

## Step 5 — Piecewise `fitness(sequence)` & `Large_constant` Analysis
Given `eval = evaluate_sequence(initial_state, sequence)`:

$$\text{fitness}(A) = \begin{cases}
0.0, & \text{if } \text{is\_lethal} \land \text{lethal\_mode}=\text{zero\_fitness} \\
\text{Large\_constant} - \text{path\_cost}(A), & \text{if } \text{path\_goal\_test}(s_0, A) = \text{True} \\
\max\bigl(1.0,\ \text{Base\_constant} - w_1 f(\text{min\_conflict}) - w_2 g(\text{path\_cost}) - w_{\text{inv}} \cdot \text{invalid}\bigr), & \text{otherwise}
\end{cases}$$

### Choice of `Large_constant` and Separation Guarantee
For $R = 5$ and $L = 28$:
- Every `down` move costs at most $9$ and `side` costs $1$, while a solved trajectory uses at most $10$ `down` + $5$ `side` openings (realistic max solved cost $\le 150$).
- With defaults `Large_constant = 10000.0` and `Base_constant = 2000.0`:
  - Any solved chromosome scores $\ge 10000 - 150 = 9850$.
  - Any unsolved chromosome scores $\le 2000$.
  - Any lethal chromosome under `zero_fitness` scores `0.0`.
- Thus **Solved $\gg$ Valid Unsolved $\gg$ Lethal**, and among solved sequences, **lower Sandbox `path_cost` strictly wins**, driving GA toward `optimum_path_cost`.
- Configurable scaling modes for $f, g$: `"linear"` ($x$), `"sqrt"` ($\sqrt{x}$), and `"log"` ($\ln(1+x)$).

---

## Step 6 — Mutation, Lethal Mutations & Crossover
1. **Mutation (`mutate`):** Stochastic under seeded RNG (`random.Random` / Mulberry32 `SeededRNG`), supporting all three required operators:
   - `point`: replaces one random gene $a_i$ with a different action from `action_universe`.
   - `swap`: swaps two random positions $a_i \leftrightarrow a_j$.
   - `reverse`: reverses the contiguous sub-sequence $a_{i:j+1}$ between two random indices $i \le j$.
2. **Lethal Mutation Handling (`lethal_mode`):** Because Sandbox actions have strict preconditions ($b_i > 0$ and door closed for `down`; $(2,0)$ or $(0,2)$ for `side`), mutating or crossing over sequences can create an illegal action (`is_lethal = True`):
   - `"resample"` *(default)*: rejects lethal offspring/mutations and resamples valid non-lethal mutations (up to max retries), preserving `population_size = N`.
   - `"zero_fitness"`: retains the chromosome and assigns `fitness = 0.0` so selection eliminates it naturally.
   - `"repair"`: replaces illegal steps with a legal action from `valid_actions(s_{t-1})`.
3. **Crossover (`crossover`):** Supports `single_point` and `two_point` recombination producing two offspring per parent pair.

---

## Step 7 — `select(population)` Mating-Pool Contract
- **Signature:** `select(initial_state, population, evaluated=None) -> list[list[SandAction]]`.
- Calls `fitness()` internally (when pre-computed `evaluated` scores are not passed).
- Takes a population of size $N$ and returns a **mating pool list of exact length $N$** (allowing high-fitness duplicates).
- Paired consecutively `(pool[0], pool[1]), (pool[2], pool[3]), ...` into $\lfloor N / 2 \rfloor$ parent pairs via `pair_mating_pool(pool)`.
- Supports **Roulette Wheel** (fitness-proportionate normalized sum) and **$k$-Tournament** (default $k = 4$), combined with elitism (`elitism_count = 2`).
