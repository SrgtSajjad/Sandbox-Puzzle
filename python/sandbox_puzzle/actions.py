"""Action definitions for the two-column sand-door puzzle."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

ActionKind = Literal["down", "side"]


@dataclass(frozen=True, slots=True)
class SandAction:
    """Open a vertical trapdoor below a box, or a horizontal side door in a row.

    Attributes:
        kind: ``"down"`` for a vertical trapdoor, ``"side"`` for a horizontal divider.
        index: For ``"down"``, the box index (``0 <= index < 2*rows``).
               For ``"side"``, the row number (``0 <= index < rows``), where row 0
               is the topmost row.
    """

    kind: ActionKind
    index: int

    # ---- short string codec ----

    def code(self) -> str:
        """Compact string representation: ``D0``..``D9`` or ``S0``..``S4``."""
        prefix = "D" if self.kind == "down" else "S"
        return f"{prefix}{self.index}"

    @classmethod
    def from_code(cls, code: str) -> SandAction:
        kind: ActionKind = "down" if code[0] == "D" else "side"
        return cls(kind=kind, index=int(code[1:]))

    def describe(self, rows: int) -> str:
        """Human-readable description of this action."""
        if self.kind == "side":
            display_row = rows - self.index
            return f"Side door in Row {display_row} (equalise left/right)"
        col = "Left" if self.index % 2 == 0 else "Right"
        storage_row = self.index // 2
        display_row = rows - storage_row
        below_row = storage_row + 1
        if below_row >= rows:
            target = "Bucket"
        else:
            target = f"Row {rows - below_row} {col}"
        return f"Vertical door below Row {display_row} {col} → {target}"


@lru_cache(maxsize=16)
def action_universe(rows: int) -> tuple[SandAction, ...]:
    """Return the canonical ordered tuple of all possible actions for *rows* rows.

    Order: ``down(0), down(1), ..., down(2*rows-1), side(0), ..., side(rows-1)``.
    Total = ``3 * rows`` actions (``2*rows`` vertical + ``rows`` side).
    """
    actions: list[SandAction] = []
    for i in range(2 * rows):
        actions.append(SandAction("down", i))
    for r in range(rows):
        actions.append(SandAction("side", r))
    return tuple(actions)
