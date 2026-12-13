"""Whose a pixel is that the masks of two parts claim: the part's that it looks like."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from rigfit.pipeline import match  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_an_overlap_goes_to_the_part_it_looks_like(monkeypatch) -> None:
    n = 16
    monkeypatch.setattr(match, "patches", lambda x: torch.ones(len(x), n, n, 1, device=x.device))  # colour alone tells here
    looks = {"red": (1.0, 0.0, 0.0), "blue": (0.0, 0.0, 1.0)}
    monkeypatch.setattr(match, "_looks", lambda part, ren: (torch.ones(1, 1, device="cuda"), match._lab(torch.tensor([looks[part]], device="cuda"))))
    picture = np.zeros((128, 128, 3), np.uint8)
    picture[:, :64, 0] = picture[:, 64:, 2] = 255
    claims = np.zeros((2, 128, 128), bool)
    claims[0], claims[1, 32:] = True, True  # the first's mask reaches over all of the second
    found = match.settle({"front": SimpleNamespace(fg=np.ones((128, 128), bool))}, {"front": picture}, {"front": claims, "back": claims[:1]}, ["red", "blue"], None)
    assert list(found) == ["front"]
    there, labels = found["front"]
    assert np.array_equal(there, claims[1])
    whole = np.zeros((128, 128), int)
    whole[there] = labels
    assert (whole[40:, 8:56] == 1).all() and (whole[40:, 72:120] == 2).all()
