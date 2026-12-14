"""Whose a pixel is that the masks of two parts claim: the part's that it looks like."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from partfit.pipeline import match  # noqa: E402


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_parts_that_look_the_same_are_told_apart_by_where_the_solved_scene_has_them(monkeypatch) -> None:
    from partfit.core.types import Mesh
    from partfit.pipeline.common import NvDiffRenderer, OrthoCamera

    n = 64
    monkeypatch.setattr(match, "_looks", lambda part, ren: None)
    monkeypatch.setattr(match, "_alike", lambda picture, fg, known, device: torch.tensor([0.0, 0.52, 0.5], device=device).view(3, 1, 1).expand(3, n, n))  # the first part looks a little more like every place
    left, right = np.zeros((n, n), bool), np.zeros((n, n), bool)
    left[16:48, 8:24], right[16:48, 40:56] = True, True
    monkeypatch.setattr(match, "pieces", lambda pictures, shown, device: {"front": [torch.tensor(m, device=device) for m in (left, right)]})
    cam = OrthoCamera("front", np.float32([1, 0, 0]), np.float32([0, 1, 0]), np.float32([0, 0, -1]), np.zeros(3, np.float32), px_per_m=32.0, img_size=n)
    views, ren = {"front": SimpleNamespace(fg=left | right, cam=cam)}, NvDiffRenderer()

    def board(x0: float, x1: float, z: float) -> Mesh:
        return Mesh(np.array([[x0, -0.5, z], [x1, -0.5, z], [x1, 0.5, z], [x0, 0.5, z]]), np.array([[0, 1, 2], [0, 2, 3]]))

    def labels(posed):
        return match.label_pictures(views, {"front": None}, None, [None, None], ren, posed=posed)["front"]

    assert (labels(None)[left | right] == 1).all()
    found = labels([board(-0.1, 0.1, -0.5), board(-0.75, -0.25, 0.0), board(0.25, 0.75, 0.0)])
    assert (found[left] == 1).all() and (found[right] == 2).all() and not found[~(left | right)].any()
