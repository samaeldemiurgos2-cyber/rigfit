"""A base with other proportions than the pictures show: found by aim(), and put right on the model or on the pictures."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from partfit.core.types import Animation, Asset, Mesh, Track  # noqa: E402
from partfit.pipeline.calibrate import CalibratedConceptView, picture  # noqa: E402
from partfit.pipeline.common import OrthoCamera  # noqa: E402
from partfit.pipeline.reshape import aim  # noqa: E402
from partfit.pipeline.warp import stretch_asset, stretch_pictures  # noqa: E402

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the rasteriser needs CUDA")
PIXELS = 128
AXES = np.eye(3)[:, [0, 2, 1]] * [1, 1, -1]  # side +x, up +z, forward -y
FRONT = OrthoCamera("front", right=np.array([1.0, 0, 0]), up=np.array([0, 0, 1.0]), ray=np.array([0, 1.0, 0]), center_3d=np.zeros(3), px_per_m=float(PIXELS), img_size=PIXELS, z_half=2.0)
LEFT = replace(FRONT, name="left", right=np.array([0, 1.0, 0]), ray=np.array([-1.0, 0, 0]))
STRETCH = np.array([1.1, 1.25, 0.8])


@dataclass
class _Grounding:
    parts: dict
    label_maps: dict


def _skinned(asset: Asset, local: np.ndarray | None = None) -> np.ndarray:
    m = asset.meshes[0]
    weights = m.skin.weights / m.skin.weights.sum(1, keepdims=True)
    palette = asset.skeleton.palette(local)[m.skin.joints]
    return np.einsum("nj,njab,nb->na", weights, palette, np.column_stack([m.vertices, np.ones(len(m.vertices))]))[:, :3]


def test_a_stretched_base_keeps_its_foot_and_its_rest_pose_and_its_joints_go_along(humanoid) -> None:
    out = stretch_asset(humanoid, STRETCH, AXES)
    old, new = humanoid.meshes[0].vertices, out.meshes[0].vertices
    assert np.allclose(np.ptp(new @ AXES, axis=0), np.ptp(old @ AXES, axis=0) * STRETCH)
    assert new[:, 2].min() == pytest.approx(old[:, 2].min())
    assert np.allclose(_skinned(out), new)
    heads = out.skeleton.globals()[:, :3, 3]
    assert heads[2, 2] - heads[0, 2] == pytest.approx(STRETCH[1] * 0.8)


def test_an_animation_moves_the_stretched_base_as_far_as_it_is_longer(humanoid) -> None:
    rest = humanoid.skeleton.rest_local
    up = np.array([0, 0, 0.2])
    walk = Animation("walk", tuple(Track(j, "translation", [0.0, 1.0], np.stack([rest[j, :3, 3], rest[j, :3, 3] + up])) for j in (0, 1)))
    out = stretch_asset(replace(humanoid, animations=(walk,)), STRETCH, AXES)
    for j, track in enumerate(out.animations[0].tracks):
        assert np.allclose(track.values[0], out.skeleton.rest_local[j, :3, 3])
        assert np.allclose(track.values[1] - track.values[0], up * STRETCH[1])


def _seen(corners: np.ndarray, camera: OrthoCamera) -> np.ndarray:
    """(PIXELS, PIXELS) 0 where the octahedron with those corners, about the origin, shows, -1 around it."""
    wide, high = 0.5 * np.ptp(camera.world_to_px(corners), axis=0)
    at = np.abs(np.arange(PIXELS) + 0.5 - 0.5 * PIXELS)
    return np.where(at[None] / wide + at[:, None] / high < 1, 0, -1)


@needs_gpu
def test_aim_finds_the_proportions_and_either_side_can_be_given_the_others() -> None:
    corners = np.concatenate([np.diag([0.25, 0.2, 0.3]), -np.diag([0.25, 0.2, 0.3])])
    mesh = Mesh(corners, [[x, y, z] for x in (0, 3) for y in (1, 4) for z in (2, 5)])
    base = torch.tensor(mesh.vertices, dtype=torch.float32), torch.tensor(mesh.faces, dtype=torch.int32)
    true = mesh.vertices @ (AXES * STRETCH) @ AXES.T
    labels = {c.name: _seen(true, c) for c in (FRONT, LEFT)}
    _, report = aim(base, [FRONT, LEFT], np.stack(list(labels.values())), axes=AXES)
    found = np.array(report["stretch"])
    assert np.allclose(found / found[0], STRETCH / STRETCH[0], rtol=0.02)

    views = {}
    for c in (FRONT, LEFT):
        fg = labels[c.name] == 0
        rgb = np.where(fg[..., None], 80, 240).astype(np.uint8).repeat(3, -1)
        blank = {f: None for f in CalibratedConceptView.__dataclass_fields__ if f not in ("name", "cam", "rgb", "rgb_t", "fg", "fg_t", "sdf_out", "sdf_out_t")}
        views[c.name] = CalibratedConceptView(name=c.name, cam=c, **picture(rgb, fg, "cuda"), **blank)
    grounding = _Grounding(parts={}, label_maps={v: np.where(m == 0, 1, 0).astype(np.int32) for v, m in labels.items()})
    out, masks = stretch_pictures(views, grounding, found, AXES)
    for c in (FRONT, LEFT):
        own = np.ptp(c.world_to_px(mesh.vertices), axis=0)
        ys, xs = np.nonzero(out[c.name].fg)
        assert (np.ptp(xs) + 1) / (np.ptp(ys) + 1) == pytest.approx(own[0] / own[1], rel=0.05)
        assert np.array_equal(masks.label_maps[c.name] == 1, out[c.name].fg)
