"""Where the pictures show the base with other proportions than the given model has, bring the two together.

What is found is affine: how much longer the base should be along each of its own three axes (Stage 2b, aim()).
``model`` gives the base model those proportions, its skeleton and animations with it; ``image`` leaves the model
and gives the pictures the model's; ``none`` does not look. A base that already fits is left alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from PIL import Image

from rigfit.core.types import Asset, Mesh, Skeleton, Track
from rigfit.pipeline import common as C
from rigfit.pipeline.calibrate import picture

ENOUGH = 0.01  # proportions that move no point of the base by more than this share of a picture are as good as right


def needed(stretch: Sequence[float], base: np.ndarray, axes: np.ndarray, px_per_m: float, img_size: int) -> bool:
    """Whether those proportions move a point of the base (N, 3) further than ENOUGH."""
    along = base @ axes
    return float((0.5 * np.ptp(along, axis=0) * np.abs(np.asarray(stretch) - 1.0)).max() * px_per_m / img_size) > ENOUGH


def stretch_asset(asset: Asset, stretch: Sequence[float], axes: np.ndarray) -> Asset:
    """The asset, longer along the axes (the columns of a rotation) by those factors, from the middle of its foot (the second axis is up).

    Joints keep their orientation and move with the surface, so the rest pose is the stretched model exactly.
    """
    points = np.concatenate([m.vertices for m in asset.meshes]) @ axes
    lo, hi = points.min(0), points.max(0)
    foot = axes @ np.array([0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2])])
    matrix = (axes * np.asarray(stretch, dtype=float)) @ axes.T

    def moved(p: np.ndarray) -> np.ndarray:
        return (p - foot) @ matrix + foot  # the matrix is symmetric

    def mesh(m: Mesh) -> Mesh:
        attributes = dict(m.attributes)
        if "NORMAL" in attributes:
            attributes["NORMAL"] = C.unit(attributes["NORMAL"] @ np.linalg.inv(matrix))
        if "TANGENT" in attributes:
            t = attributes["TANGENT"]
            attributes["TANGENT"] = np.column_stack([C.unit(t[:, :3] @ matrix), t[:, 3]])
        return replace(m, vertices=moved(m.vertices), attributes=attributes)

    skeleton, animations = asset.skeleton, asset.animations
    if skeleton is not None:
        def placed(matrices: np.ndarray) -> np.ndarray:
            out = matrices.copy()
            out[:, :3, 3] = moved(matrices[:, :3, 3])
            return out

        world, new = skeleton.globals(), placed(skeleton.globals())
        rest = np.stack([g if p < 0 else np.linalg.solve(new[p], g) for p, g in zip(skeleton.parents, new)])

        def track(t: Track) -> Track:
            if t.path != "translation":
                return t
            parent = skeleton.parents[t.joint]
            turn = np.eye(3) if parent < 0 else world[parent][:3, :3]  # into the axes the joint's translation is told in
            values = t.values @ (np.linalg.inv(turn) @ matrix @ turn).T
            if parent < 0:  # of a spline's rows of three, the first and last are slopes
                values[slice(1, None, 3) if t.interpolation == "CUBICSPLINE" else slice(None)] += foot - matrix @ foot
            return replace(t, values=values)

        animations = tuple(replace(a, tracks=tuple(track(t) for t in a.tracks)) for a in animations)
        skeleton = Skeleton(skeleton.names, skeleton.parents, rest, np.linalg.inv(placed(np.linalg.inv(skeleton.inverse_bind_matrices))))
    return replace(asset, meshes=tuple(mesh(m) for m in asset.meshes), skeleton=skeleton, animations=animations)


def stretch_pictures(views: dict, grounding, stretch: Sequence[float], axes: np.ndarray) -> tuple[dict, object]:
    """The views and their masks with the base's own proportions: each picture made shorter, about its middle, where the base should be longer.
    (None gets larger, so nothing leaves the picture; the cameras are aimed anew afterwards.)"""
    share = {name: [min(stretch) / float(np.abs(d @ axes).round() @ np.asarray(stretch)) for d in (view.cam.right, view.cam.up)] for name, view in views.items()}  # of its width and height

    def shrink(name: str, a: np.ndarray, how=Image.Resampling.NEAREST, fill=0) -> np.ndarray:
        (wide, high), (h, w) = share[name], a.shape[:2]
        back = (1 / wide, 0, 0.5 * w * (1 - 1 / wide), 0, 1 / high, 0.5 * h * (1 - 1 / high))  # from a new pixel to where it was
        kind = np.uint8 if a.dtype == bool else a.dtype
        return np.asarray(Image.fromarray(a.astype(kind)).transform((w, h), Image.Transform.AFFINE, back, how, fillcolor=fill)).astype(a.dtype)

    out = {}
    for name, view in views.items():
        paper = tuple(int(c) for c in np.median(np.concatenate([view.rgb[0], view.rgb[-1], view.rgb[:, 0], view.rgb[:, -1]]), 0))
        rgb, fg = shrink(name, view.rgb, Image.Resampling.BICUBIC, paper), shrink(name, view.fg)
        out[name] = replace(view, **picture(rgb, fg, view.rgb_t.device))

    def box(name: str, b: Sequence[float]) -> list[float]:
        wide, high = share[name]
        return [500 + (c - 500) * k for c, k in zip(b, (high, wide, high, wide))]

    parts = {pid: replace(p, instance_masks={v: [shrink(v, m) for m in ms] for v, ms in p.instance_masks.items()}, union_masks={v: shrink(v, m) for v, m in p.union_masks.items()},
                          boxes_raw={v: [{**i, "box_2d": box(v, i["box_2d"])} for i in found] for v, found in p.boxes_raw.items() if v in views}) for pid, p in grounding.parts.items()}
    return out, replace(grounding, parts=parts, label_maps={v: shrink(v, m) for v, m in grounding.label_maps.items()})
