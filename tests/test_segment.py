"""Which SAM is asked, and which of its answers is taken."""

from __future__ import annotations

import numpy as np
import pytest

from rigfit.pipeline import segment as S

REGION = S.Region("front", "red cape", (0.25, 0.25, 0.75, 0.75), inside=((0.5, 0.5),), outside=((0.1, 0.1),))
PICTURES = {"front": np.zeros((40, 40, 3), np.uint8)}


def _mask(y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((40, 40), bool)
    m[y0:y1, x0:x1] = True
    return m


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for variables in S.PROVIDERS.values():
        for v in variables:
            monkeypatch.delenv(v, raising=False)


def test_a_mask_fits_by_its_box_and_by_the_points() -> None:
    assert S.fits(_mask(10, 30, 10, 30), REGION) == 1.0
    assert S.fits(_mask(10, 30, 10, 20), REGION) == 0.25  # half the box, and it misses the point
    assert S.fits(_mask(0, 0, 0, 0), REGION) == 0.0


@pytest.mark.parametrize("variable", ["FAL_KEY", "FAL_API_KEY"])
def test_the_hosted_model_is_asked_where_a_key_is_set_and_the_local_one_otherwise(variable, monkeypatch) -> None:
    part, all_of_it = _mask(10, 30, 10, 30), _mask(0, 40, 0, 40)
    monkeypatch.setattr(S, "_ask_fal", lambda pictures, regions, key: [[(all_of_it, 0.9), (part, 0.8)]])
    monkeypatch.setattr(S, "_ask_local", lambda pictures, regions, device: [[]])
    (nothing,), by = S.segment(PICTURES, [REGION])
    assert not nothing.any() and by == "SAM 2.1 (local)"
    monkeypatch.setenv(variable, "x")
    (mask,), by = S.segment(PICTURES, [REGION])
    assert np.array_equal(mask, part) and by == "SAM 3.1 (fal)"


def test_the_local_model_steps_in_where_the_hosted_one_fails(monkeypatch) -> None:
    def refuse(*_):
        raise RuntimeError("hosted SAM 3.1: HTTP 403")

    part = _mask(10, 30, 10, 30)
    monkeypatch.setenv("FAL_KEY", "x")
    monkeypatch.setattr(S, "_ask_fal", refuse)
    monkeypatch.setattr(S, "_ask_local", lambda pictures, regions, device: [[(part, 0.8)]])
    with pytest.warns(UserWarning, match="HTTP 403"):
        (mask,), by = S.segment(PICTURES, [REGION])
    assert np.array_equal(mask, part) and by == "SAM 2.1 (local)"
