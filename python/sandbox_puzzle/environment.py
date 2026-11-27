"""Two-column sand-door puzzle environment with settling physics and non-uniform costs."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

from .actions import SandAction, action_universe
from .state import SandState


# ---------------------------------------------------------------------------
# Sequence execution result
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SequenceEvaluation:
    """Outcome of executing an action sequence from an initial state."""

    solved: bool
    final_state: SandState
    path_cost: int
    steps_executed: int
    invalid_moves: int
    conflict_number: int           # conflict at final or goal state
    min_conflict_along_path: int   # minimum conflict observed along trajectory
    trajectory: tuple[SandState, ...]
    executed_actions: tuple[SandAction, ...]
    conflict_trajectory: tuple[int, ...]
    is_lethal: bool                # True if any action was illegal


# ---------------------------------------------------------------------------
# Difficulty presets
# ---------------------------------------------------------------------------

DIFFICULTY_PRESETS: dict[str, dict] = {
    "easy": {
        "label": "Easy (light fill)",
        "boxes": (0, 0, 0, 0, 1, 0, 0, 2, 0, 0),
        "rows": 5,
    },
    "medium": {
        "label": "Medium (moderate fill)",
        "boxes": (2, 0, 1, 1, 0, 2, 0, 0, 1, 0),
        "rows": 5,
    },
    "hard": {
        "label": "Hard (heavy fill)",
        "boxes": (2, 2, 1, 2, 2, 1, 0, 2, 1, 2),
        "rows": 5,
    },
    "classic_funnel": {
        "label": "Classic Funnel (needs side doors)",
        "boxes": (2, 0, 0, 2, 2, 0, 0, 2, 2, 0),
        "rows": 5,
    },
}


# ---------------------------------------------------------------------------
# Main environment
# ---------------------------------------------------------------------------

class SandboxEnvironment:
    """Two-column apparatus with a shared bucket beneath the bottom row.

    Boxes are stored top-to-bottom, left-then-right:
        index = 2 * row + column   (row 0 = top, col 0 = left, col 1 = right)
    Display row numbers run bottom-to-top (Row 1 = bottom).
    """

    def __init__(self, rows: int = 5) -> None:
        if not isinstance(rows, int) or rows < 1:
            raise ValueError("rows must be a positive integer.")
        self.rows = rows

    # ---- validation ----

    def validate(self, state: SandState) -> None:
        """Raise ValueError if *state* is not a well-formed settled state."""
        if not isinstance(state, SandState):
            raise ValueError("state must be a SandState.")
        n = 2 * self.rows
        if not isinstance(state.boxes, tuple) or len(state.boxes) != n:
            raise ValueError(f"boxes must be a tuple of length {n}.")
        if any(b not in (0, 1, 2) for b in state.boxes):
            raise ValueError("Box amounts must be 0, 1, or 2.")
        if not isinstance(state.opened, int) or not (0 <= state.opened < (1 << n)):
            raise ValueError("Invalid opened bitmask.")

        for idx in range(n):
            if not state.opened & (1 << idx):
                continue
            below = idx + 2
            has_supply = self._has_upstream_supply(idx, state.boxes, state.opened)
            if state.boxes[idx] == 0 and not has_supply:
                raise ValueError(
                    f"Empty open door at index {idx} with no upstream supply."
                )
            if below < n and state.boxes[idx] > 0 and state.boxes[below] < 2:
                raise ValueError(
                    f"Open door at {idx} has sand but destination {below} is not full."
                )
            if below >= n and state.boxes[idx] > 0:
                raise ValueError(
                    f"Open bucket door at {idx} must have an empty source box."
                )

    # ---- goal test ----

    @staticmethod
    def goal_test(state: SandState) -> bool:
        """Return True iff all sand boxes are empty."""
        return not any(state.boxes)

    # ---- total and bucket sand ----

    def total_sand(self, state: SandState) -> int:
        return sum(state.boxes)

    def bucket_units(self, state: SandState, initial_total: int) -> int:
        return initial_total - sum(state.boxes)

    # ---- naming helpers ----

    def box_name(self, index: int) -> str:
        col = "Left" if index % 2 == 0 else "Right"
        display_row = self.rows - index // 2
        return f"Row {display_row} {col}"

    # ---- legal actions ----

    def valid_actions(self, state: SandState) -> list[SandAction]:
        """Return legal actions in deterministic bottom-row-first order."""
        available: list[SandAction] = []
        for row in range(self.rows - 1, -1, -1):
            for idx in (2 * row, 2 * row + 1):
                if state.boxes[idx] > 0 and not (state.opened & (1 << idx)):
                    available.append(SandAction("down", idx))
            left, right = state.boxes[2 * row], state.boxes[2 * row + 1]
            if (left, right) in ((2, 0), (0, 2)):
                available.append(SandAction("side", row))
        return available

    # ---- transition ----

    def result_fast(self, state: SandState, action: SandAction) -> SandState:
        """Fast transition skipping redundant full-board validation (for trusted search loops)."""
        boxes = list(state.boxes)
        opened = state.opened
        if action.kind == "side":
            first = 2 * action.index
            boxes[first] = 1
            boxes[first + 1] = 1
        else:
            opened |= 1 << action.index
        opened = self._settle(boxes, opened)
        return SandState(tuple(boxes), opened)

    def result(self, state: SandState, action: SandAction) -> SandState:
        """Apply one legal door opening and settle all open vertical doors."""
        self.validate(state)
        self._validate_action(action)
        if action not in self.valid_actions(state):
            raise ValueError(f"Illegal action: {action}")
        return self.result_fast(state, action)

    def successors(self, state: SandState) -> Iterator[tuple[SandAction, SandState]]:
        """Yield (action, successor_state) pairs."""
        for action in self.valid_actions(state):
            yield action, self.result(state, action)

    # ---- non-uniform step cost ----

    def step_cost(
        self, before: SandState, action: SandAction, after: SandState
    ) -> int:
        """Compute the non-uniform opening cost.

        - ``side(row)`` costs **1**.
        - ``down(index)`` costs **1 + 2 * (source_before + source_after)**.
        """
        if action.kind == "side":
            return 1
        source_before = before.boxes[action.index]
        source_after = after.boxes[action.index]
        return 1 + 2 * (source_before + source_after)

    # ---- settling physics ----

    def _settle(self, boxes: list[int], opened: int) -> int:
        """Settle bottom-to-top repeatedly, closing unfed empty doors."""
        while True:
            changed = False
            for row in range(self.rows - 1, -1, -1):
                for idx in (2 * row, 2 * row + 1):
                    bit = 1 << idx
                    if not (opened & bit):
                        continue

                    below = idx + 2
                    if below < len(boxes):
                        moved = min(boxes[idx], 2 - boxes[below])
                        if moved:
                            boxes[idx] -= moved
                            boxes[below] += moved
                            changed = True
                    else:
                        # Drain into bucket
                        if boxes[idx]:
                            boxes[idx] = 0
                            changed = True

                    # Close unfed empty doors
                    if boxes[idx] == 0 and not self._has_upstream_supply(
                        idx, boxes, opened
                    ):
                        opened &= ~bit
                        changed = True
            if not changed:
                return opened

    @staticmethod
    def _has_upstream_supply(
        index: int, boxes: list[int] | tuple[int, ...], opened: int
    ) -> bool:
        """Whether a consecutive open-door chain above contains sand."""
        above = index - 2
        while above >= 0 and (opened & (1 << above)):
            if boxes[above]:
                return True
            above -= 2
        return False

    # ---- action validation helper ----

    def _validate_action(self, action: SandAction) -> None:
        if not isinstance(action, SandAction):
            raise ValueError("action must be a SandAction.")
        if action.kind == "down":
            if not (0 <= action.index < 2 * self.rows):
                raise ValueError("Vertical-door index out of range.")
        elif action.kind == "side":
            if not (0 <= action.index < self.rows):
                raise ValueError("Side-door row out of range.")
        else:
            raise ValueError("Action kind must be 'down' or 'side'.")

    # ---- presets ----

    def get_preset(self, name: str) -> SandState:
        """Return a preset initial state."""
        preset = DIFFICULTY_PRESETS.get(name)
        if preset is None:
            raise ValueError(
                f"Unknown preset {name!r}. Available: {list(DIFFICULTY_PRESETS)}"
            )
        if preset["rows"] != self.rows:
            raise ValueError(
                f"Preset {name!r} is for {preset['rows']} rows, not {self.rows}."
            )
        return SandState(boxes=tuple(preset["boxes"]), opened=0)

    # ---- random state generation ----

    def generate_random_state(
        self,
        seed: int = 42,
        min_sand: int = 2,
        max_fill_ratio: float = 0.75,
    ) -> SandState:
        """Generate a random, non-goal, settled initial state (opened=0)."""
        rng = random.Random(seed)
        n = 2 * self.rows
        max_total = int(2 * n * max_fill_ratio)
        while True:
            boxes = tuple(rng.choices([0, 1, 2], weights=[0.35, 0.25, 0.40], k=n))
            if sum(boxes) < min_sand or sum(boxes) > max_total:
                continue
            state = SandState(boxes=boxes, opened=0)
            if not self.goal_test(state):
                return state

    def generate_random_states(
        self,
        count: int = 100,
        base_seed: int = 42,
    ) -> list[SandState]:
        """Generate *count* distinct, non-goal, settled initial states."""
        seen: set[tuple[int, ...]] = set()
        states: list[SandState] = []
        seed = base_seed
        while len(states) < count:
            state = self.generate_random_state(seed=seed)
            if state.boxes not in seen:
                seen.add(state.boxes)
                states.append(state)
            seed += 1
        return states

    # ---- sequence execution (Steps 2–4) ----

    def execute_sequence(
        self,
        initial_state: SandState,
        sequence: Sequence[SandAction],
        conflict_fn: Optional[object] = None,
        record_trajectory: bool = False,
    ) -> SequenceEvaluation:
        """Execute a fixed-length chromosome from *initial_state*.

        Halts early when ``goal_test`` is reached.  Tracks min conflict along
        the trajectory and counts invalid/lethal moves.
        """
        from .heuristics import conflict_number as default_conflict_fn

        cfn = conflict_fn if conflict_fn is not None else default_conflict_fn

        self.validate(initial_state)
        state = initial_state
        cost = 0
        invalid = 0
        is_lethal = False
        executed: list[SandAction] = []
        trajectory: list[SandState] = [state] if record_trajectory else []
        conflicts: list[int] = [cfn(state)]
        min_conflict = conflicts[0]

        for action in sequence:
            if self.goal_test(state):
                break

            legal = self.valid_actions(state)
            if action not in legal:
                invalid += 1
                is_lethal = True
                continue

            before = state
            state = self.result_fast(state, action)
            cost += self.step_cost(before, action, state)
            executed.append(action)
            if record_trajectory:
                trajectory.append(state)
            c = cfn(state)
            conflicts.append(c)
            if c < min_conflict:
                min_conflict = c

        final_conflict = cfn(state)
        return SequenceEvaluation(
            solved=self.goal_test(state),
            final_state=state,
            path_cost=cost,
            steps_executed=len(executed),
            invalid_moves=invalid,
            conflict_number=final_conflict,
            min_conflict_along_path=min_conflict,
            trajectory=tuple(trajectory),
            executed_actions=tuple(executed),
            conflict_trajectory=tuple(conflicts),
            is_lethal=is_lethal,
        )

    # ---- Step 3: path_goal_test / successful_path_test ----

    def path_goal_test(
        self,
        initial_state: SandState,
        sequence: Sequence[SandAction],
    ) -> bool:
        """Return True iff executing *sequence* from *initial_state* reaches a goal."""
        return self.execute_sequence(initial_state, sequence).solved

    successful_path_test = path_goal_test  # alias
