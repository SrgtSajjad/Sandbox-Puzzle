"""Immutable state representation for the two-column sand-door puzzle."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SandState:
    """Settled board state.

    Attributes:
        boxes: Immutable tuple of integer half-box sand units in {0, 1, 2}
               stored top-to-bottom, left-then-right.  Length = 2 * rows.
               0 = empty, 1 = half-full, 2 = full.
        opened: Integer bitmask of currently open vertical trapdoors
                (0 <= opened < 2^(2*rows)).
    """

    boxes: tuple[int, ...]
    opened: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.boxes, tuple):
            object.__setattr__(self, "boxes", tuple(self.boxes))

    # ---- convenience properties ----

    @property
    def total_sand(self) -> int:
        """Total sand half-units remaining on the board."""
        return sum(self.boxes)

    @property
    def nonempty_count(self) -> int:
        """Number of boxes with sand > 0."""
        return sum(1 for b in self.boxes if b > 0)

    @property
    def is_empty(self) -> bool:
        """True iff all boxes are empty (goal state)."""
        return not any(self.boxes)

    # ---- serialisation helpers ----

    def to_dict(self) -> dict:
        return {"boxes": list(self.boxes), "opened": self.opened}

    @classmethod
    def from_dict(cls, d: dict) -> SandState:
        return cls(boxes=tuple(d["boxes"]), opened=d.get("opened", 0))

    def __repr__(self) -> str:
        return f"SandState(boxes={self.boxes}, opened=0b{self.opened:0{len(self.boxes)}b})"
