"""Which part the pictures show where, told by what the parts look like: by their DINOv2 patch features and their colour.

Where the masks of several parts overlap, this settles whose a pixel is. And it can do without a VLM altogether: SAM 2.1 cuts every
picture into pieces, prompted by nothing but a grid of points, and each piece goes to the 3D model, a part or the bare base, whose
renderings look most like it. Once the parts are solved from that, their places tell more, and it is done again with them. That costs nothing and sends nothing anywhere, but it takes a part for the base where
the two look alike (armour shaped like the head under it): see docs/quickstart.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from partfit.core.types import Mesh
from partfit.pipeline import common as C
from partfit.pipeline.features import patches
from partfit.pipeline.segment import pieces

SIDES, TURNS, SIZE = 24, 4, 448  # a model is rendered from so many directions, so many ways up each, so large
COLOUR = 0.01  # what one step of difference in colour (CIELAB) counts for, against the cosine between features
PLACE = 0.1  # what it counts for, against the same, that the solved scene shows the part there


def label_pictures(views: Mapping, pictures: Mapping[str, np.ndarray], base: C.GpuMesh, parts: Sequence[C.GpuMesh], ren: C.NvDiffRenderer, device: str = "cuda", posed: Sequence[Mesh] | None = None) -> dict[str, np.ndarray]:
    """Per view (H, W), as large as its foreground mask: 0 where it shows the base or nothing, k where it shows the k-th part.
    ``posed`` is the scene as solved so far, the base and then the parts: what it shows at a place counts as well as what the place looks like."""
    known, cut = [_looks(m, ren) for m in (base, *parts)], pieces(pictures, {vn: v.fg for vn, v in views.items()}, device)
    there, out = _where(posed, views, ren, device) if posed else {}, {}
    for vn, view in views.items():
        alike, shown = _alike(pictures[vn], view.fg, known, device) + PLACE * there.get(vn, 0.0), torch.tensor(view.fg, device=device)
        labels = torch.where(shown, alike.argmax(0), 0)
        for piece in sorted(cut[vn], key=lambda m: -int(m.sum())):  # every pixel goes with the smallest piece it is in
            labels[piece] = alike[:, piece].mean(1).argmax()
        out[vn] = labels.cpu().numpy().astype(np.int32)
    return out


def settle(views: Mapping, pictures: Mapping[str, np.ndarray], claims: Mapping[str, np.ndarray], parts: Sequence[C.GpuMesh], ren: C.NvDiffRenderer, device: str = "cuda") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Where the masks of several parts (``claims``, per view (K, H, W)) overlap, and which part each pixel there goes to, counted from 1: of those whose masks claim it, the one it looks most like."""
    several = {vn: c.sum(0) > 1 for vn, c in claims.items() if (c.sum(0) > 1).any()}
    known = [_looks(m, ren) for m in parts] if several else []
    out = {}
    for vn, there in several.items():
        alike = _alike(pictures[vn], views[vn].fg, known, device).masked_fill(~torch.tensor(claims[vn], device=device), -torch.inf)
        out[vn] = there, alike.argmax(0).cpu().numpy()[there] + 1
    return out


@torch.no_grad()
def _where(posed: Sequence[Mesh], views: Mapping, ren: C.NvDiffRenderer, device: str) -> dict[str, torch.Tensor]:
    """Per view (K, H, W): 1 where the k-th of the models is seen, the others standing where they do; the first is the base, and also stands for nothing at all."""
    verts, faces = ([torch.tensor(np.ascontiguousarray(a), dtype=kind, device=device) for a in some] for some, kind in (([m.vertices for m in posed], torch.float32), ([m.faces for m in posed], torch.int32)))
    each = [one.expand(len(v), -1) for one, v in zip(torch.eye(len(posed), device=device), verts)]
    seen = ren.render_joint_scene(verts, faces, each, [v.cam for v in views.values()], resolution=next(iter(views.values())).cam.img_size, antialias=False)[0].permute(0, 3, 1, 2)
    return dict(zip(views, torch.cat([1 - seen[:, 1:].sum(1, keepdim=True), seen[:, 1:]], 1)))


def _lab(rgb: torch.Tensor) -> torch.Tensor:
    """CIELAB colours of sRGB ones (..., 3) from 0 to 1."""
    to_xyz = rgb.new_tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ to_xyz.T / rgb.new_tensor([0.95047, 1.0, 1.08883])
    f = torch.where(xyz > 0.008856, xyz.clamp(min=0) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _seen(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per patch of images (N, H, W, 3): its features and its mean colour."""
    features = patches(images.permute(0, 3, 1, 2))
    return features, F.adaptive_avg_pool2d(_lab(images).permute(0, 3, 1, 2), features.shape[1]).permute(0, 2, 3, 1)


@torch.no_grad()
def _looks(model: C.GpuMesh, ren: C.NvDiffRenderer) -> tuple[torch.Tensor, torch.Tensor]:
    """The features and colours of every patch of the model's renderings from all around."""
    lo, hi = model.verts_full.amin(0), model.verts_full.amax(0)
    middle = 0.5 * (lo + hi)
    px_per_m, cams = SIZE / (2.1 * float((model.verts_full - middle).norm(dim=1).max())), []
    for k in range(SIDES):  # evenly over the sphere
        z, around = 1 - 2 * (k + 0.5) / SIDES, k * np.pi * (3 - 5**0.5)
        ray = np.array([np.cos(around) * (1 - z * z) ** 0.5, np.sin(around) * (1 - z * z) ** 0.5, z])
        a = C.unit(np.cross(ray, [0.0, 0.0, 1.0]))
        b = np.cross(a, ray)
        for turn in np.arange(TURNS) * 2 * np.pi / TURNS:
            right = np.cos(turn) * a + np.sin(turn) * b
            cams.append(C.OrthoCamera("", right, np.cross(right, ray), ray, middle.cpu().numpy(), px_per_m, SIZE))
    features, colours = [], []
    for i in range(0, len(cams), 16):
        shown, alpha, _ = ren.render_views_vcol(model.verts_full, model.faces_full, model.vcol_full, model.norms_full, cams[i : i + 16], resolution=SIZE, shade=True, antialias=True, bg_color=0.5)
        f, c = _seen(shown)
        on = F.adaptive_avg_pool2d(alpha[..., 0][:, None], f.shape[1])[:, 0] > 0.9
        features.append(f[on])
        colours.append(c[on])
    return torch.cat(features), torch.cat(colours)


@torch.no_grad()
def _alike(picture: np.ndarray, fg: np.ndarray, known: Sequence[tuple[torch.Tensor, torch.Tensor]], device: str) -> torch.Tensor:
    """(K, H, W) how much every pixel looks like each of the models known: looked at all at once, and closer up in seven windows."""
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    half = 0.55 * max(np.ptp(ys) / h, np.ptp(xs) / w)
    y, x = (ys.min() + ys.max()) / (2 * h), (xs.min() + xs.max()) / (2 * w)
    near = half / 2
    windows = [(y, x, half)] + [(y + a * near, x + b * near, near) for a in (-1, 1) for b in (-1, 1)] + [(y + a * near, x, near) for a in (-1, 0, 1)]
    whole = torch.tensor(picture / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)[None]
    total, looked = torch.zeros(len(known), h, w, device=device), torch.zeros(h, w, device=device)
    for y, x, r in windows:
        there = F.affine_grid(whole.new_tensor([[[2 * r, 0, 2 * x - 1], [0, 2 * r, 2 * y - 1]]]), (1, 3, 518, 518), align_corners=False)
        f, c = _seen(F.grid_sample(whole, there, padding_mode="border", align_corners=False).permute(0, 2, 3, 1))
        n, f, c = f.shape[1], f[0].flatten(0, 1), c[0].flatten(0, 1)
        score = torch.stack([(f @ features.T - COLOUR * torch.cdist(c, colours)).amax(1) for features, colours in known]).view(1, len(known), n, n)
        back = F.affine_grid(whole.new_tensor([[[0.5 / r, 0, (1 - 2 * x) / (2 * r)], [0, 0.5 / r, (1 - 2 * y) / (2 * r)]]]), (1, 1, h, w), align_corners=False)
        inside = (back[0].abs() <= 1).all(-1)
        total += F.grid_sample(score, back, padding_mode="border", align_corners=False)[0] * inside
        looked += inside
    return total / looked.clamp(min=1)
