"""What may happen to a part's shape besides being moved, turned and sized (a similarity transform, Sim(3)).

``affine`` (on or off): one matrix for the whole part, so that its proportions may change.
``deform`` (a number): a smooth free-form deformation on top, which differs from place to place. What
it costs is divided by the number: ``1`` is the default, a small amount, enough to put right what an
affine map cannot; ``0`` is never. In the contact stage (Stage 5) it scales how far the part may give way.

Kept free of GPU imports, so that the CLI can validate.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import TypeVar

__all__ = ["DEFORM_MAX", "affine", "deform", "per_part"]

DEFORM_MAX = 4.0
T = TypeVar("T")


def deform(value: float | str) -> float:
    """The value as a float, raising ``ValueError`` unless it lies in ``[0, DEFORM_MAX]``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float("nan")
    if not 0.0 <= number <= DEFORM_MAX:
        raise ValueError(f"deform must be a number from 0 to {DEFORM_MAX:g}, got {value!r}")
    return number


def affine(value: bool | int | str) -> bool:
    """The value as a bool, raising ``ValueError`` unless it is 0 or 1."""
    if str(value) not in ("0", "1", "False", "True"):
        raise ValueError(f"affine must be 0 or 1, got {value!r}")
    return str(value) in ("1", "True")


def per_part(parts: Collection[str], setting: Callable[[object], T], value: object) -> dict[str, T]:
    """Every part's value of a setting (``affine`` or ``deform``): one value for all, or a mapping from part names; parts it leaves out get 1."""
    if not isinstance(value, Mapping):
        return dict.fromkeys(parts, setting(value))
    if unknown := sorted(set(value) - set(parts)):
        raise ValueError(f"{setting.__name__} names no part: {unknown} (the parts: {sorted(parts)})")
    return {p: setting(value.get(p, 1)) for p in parts}
