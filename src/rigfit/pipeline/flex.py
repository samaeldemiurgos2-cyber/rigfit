"""Deformation budget (``flex``), kept free of GPU imports so the CLI can validate it.

``flex`` sets how freely the parts may be reshaped. When they are reshaped to the pictures
(Stage 4b), strain costs ``flex`` times less: the parts bend further. When the contact stage runs
(Stage 5), it scales how far the parts may move while intersections are resolved: the per-vertex
displacement cap and the cage drift limit are multiplied by it, and the rest-anchor stiffness is
divided by it. ``1.0`` is the default behaviour; raise it for a closer match, lower it to keep
authored shapes closer to the input. A single part may have its own value, and ``0`` there: it
never bends. Whether a part may be stretched as a whole, so that its proportions change, is a
setting of its own.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

__all__ = ["DEFAULT_FLEX", "FLEX_MAX", "FLEX_MIN", "per_part", "validate_flex", "validate_part_flex"]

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


def validate_part_flex(flex: float | str) -> float:
    """Like ``validate_flex``, for one part: ``0`` is allowed too."""
    try:
        return 0.0 if float(flex) == 0.0 else validate_flex(flex)
    except ValueError:
        raise ValueError(f"a part's flex must be 0 (never bends) or a number from {FLEX_MIN:g} to {FLEX_MAX:g}, got {flex!r}") from None


def per_part(parts: Collection[str], flex: float, part_flex: Mapping[str, float], no_stretch: Collection[str]) -> dict[str, float]:
    """Every part's own flex, once all names are known to be parts."""
    for setting, names in (("part_flex", part_flex), ("no_stretch", no_stretch)):
        if unknown := sorted(set(names) - set(parts)):
            raise ValueError(f"{setting} names no part: {unknown} (the parts: {sorted(parts)})")
    every = validate_flex(flex)
    return {p: validate_part_flex(part_flex.get(p, every)) for p in parts}
