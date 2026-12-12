"""Stage 5 deformation budget (``flex``), kept free of GPU imports so the CLI can validate it.

``flex`` scales how far Stage 5 may reshape soft (draped-shell) parts while resolving
intersections: the per-vertex displacement cap and the cage drift limit are multiplied by it,
and the rest-anchor stiffness is divided by it. Rigid parts are never reshaped. ``1.0`` is the
default behaviour; raise it when an inner layer still pokes through an outer one, lower it to
keep authored shapes closer to the input.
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
