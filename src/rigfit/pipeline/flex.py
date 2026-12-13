"""Deformation budget (``flex``), kept free of GPU imports so the CLI can validate it.

``flex`` sets how freely the parts may be reshaped. When they are reshaped to the pictures
(Stage 4b), strain costs ``flex`` times less: the parts bend further. When the contact stage runs
(Stage 5), it scales how far the parts may move while intersections are resolved: the per-vertex
displacement cap and the cage drift limit are multiplied by it, and the rest-anchor stiffness is
divided by it. Neither stage reshapes the parts marked rigid. ``1.0`` is the default behaviour;
raise it for a closer match, lower it to keep authored shapes closer to the input.
"""

from __future__ import annotations

__all__ = ["DEFAULT_FLEX", "FLEX_MAX", "FLEX_MIN", "validate_flex"]

DEFAULT_FLEX = 1.0
FLEX_MIN = 0.25
FLEX_MAX = 4.0


def validate_flex(flex: float | str) -> float:
    """Return ``flex`` as a float, raising ``ValueError`` unless it lies in ``[FLEX_MIN, FLEX_MAX]``."""
    try:
        value = float(flex)
    except (TypeError, ValueError):
        value = float("nan")
    if not FLEX_MIN <= value <= FLEX_MAX:
        raise ValueError(f"flex must be a number from {FLEX_MIN:g} to {FLEX_MAX:g}, got {flex!r}")
    return value
