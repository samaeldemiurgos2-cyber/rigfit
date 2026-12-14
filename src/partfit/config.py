"""Settings of a run in a YAML (or JSON) file: the scene's on top, every part's own under ``parts``.

    warp: model            # where the pictures show the base with other proportions: change the model, the image, or none
    contact: false
    gemini_model: null     # gemini-3.8-flash if there is a key for it; another model's name; or none
    output_mode: assembled
    part_frame: local
    parts:
      cape: {affine: true, deform: 3}
      sword: {affine: false, deform: 0}

What a file leaves out keeps its default. Every run writes the settings it used, all spelled out, to
``config.yaml`` next to its result, which can be given to the next run.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml

from partfit.pipeline.export import VALID_OUTPUT_MODES, VALID_PART_FRAMES
from partfit.pipeline.freedom import affine, deform

__all__ = ["PART", "SCENE", "WARPS", "load_config", "save_config"]

WARPS = ("model", "image", "none")


def _one_of(*allowed: object):
    def check(value: object) -> object:
        if not any(value is a or (isinstance(a, str) and value == a) for a in allowed):
            raise ValueError(f"must be one of {', '.join(str(a).lower() if isinstance(a, bool) else str(a) for a in allowed)}, got {value!r}")
        return value

    return check


def _name_or_null(value: object) -> str | None:
    if value is not None and not (isinstance(value, str) and value):
        raise ValueError(f"must be a model's name, none, or null, got {value!r}")
    return value


# every setting: its default, and what checks a value
SCENE = {"warp": ("model", _one_of(*WARPS)), "contact": (False, _one_of(False, True)), "gemini_model": (None, _name_or_null), "output_mode": ("assembled", _one_of(*VALID_OUTPUT_MODES)), "part_frame": ("local", _one_of(*VALID_PART_FRAMES))}
PART = {"affine": (True, affine), "deform": (1.0, deform)}


def _read(where: str, given: object, known: Mapping) -> dict:
    if not isinstance(given, Mapping):
        raise ValueError(f"{where}: expected settings by name, got {given!r}")
    if unknown := sorted(set(map(str, given)) - set(known)):
        raise ValueError(f"{where}: no such setting: {unknown} (there are: {sorted(known)})")
    out = {}
    for name, value in given.items():
        try:
            out[name] = known[name][1](value)
        except ValueError as exc:
            raise ValueError(f"{where}: {name}: {exc}") from exc
    return out


def load_config(path: str | Path) -> dict:
    """The file's settings: the scene's by name, and under "parts" each part's. Raises ``ValueError`` for what is not one."""
    try:
        given = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(given, Mapping):
        raise ValueError(f"{path}: expected settings by name")
    given = dict(given)
    parts = given.pop("parts", None) or {}
    if not isinstance(parts, Mapping):
        raise ValueError(f"{path}: parts: expected parts by name")
    return {**_read(str(path), given, SCENE), "parts": {str(p): _read(f"{path}: {p}", s or {}, PART) for p, s in parts.items()}}


def save_config(path: str | Path, scene: Mapping[str, object], parts: Mapping[str, Mapping[str, object]]) -> None:
    Path(path).write_text(yaml.safe_dump({**scene, "parts": {p: dict(s) for p, s in parts.items()}}, sort_keys=False), encoding="utf-8")
