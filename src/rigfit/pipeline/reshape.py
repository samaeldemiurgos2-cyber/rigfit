"""Reshape: move and bend the placed parts until the scene, seen through the cameras, shows what the pictures show.

Every part moves, turns and grows as a whole, and it bends: it gets one smooth deformation of the
space around it, a lattice of control points over its bounding box, blended by cubic B-splines, so
that seams, loose pieces and inner faces all move together. What the lattice does to a part is split in
two: an affine map, the same everywhere, and the deformation that is left. Each has its own price, and
each can be ruled out for a part; without either it keeps its shape. All of it is found at once, by
gradient descent on what the cameras see:

  seen     every part covers the pixels the pictures' label maps give it, and no others
  front    where the pictures show a part that is there but hidden, it comes in front of what hides it
  outside  no part that bends sinks into the base: it gives way by bending, and stays where the pictures
           put it (one that may not deform may be mounted into the base)
  strain   stretching and shearing a part costs, and more so where it differs from place to place

What that is too coarse to settle, stack() settles vertex by vertex on the parts that bend: where
a picture shows a part, that part lies in front, and what lies close under it is laid in order on
the ground.

Before any part is placed, aim() puts the cameras where the pictures show the base itself.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from scipy.interpolate import BSpline
from scipy.ndimage import distance_transform_edt

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline.calibrate import see_base
from rigfit.pipeline.grounding import EITHER
from rigfit.pipeline.solve_pose import twin_name
from rigfit.pipeline.warp_bvh import WarpMeshBVH, warp_sdf

LATTICE = 5  # control points along each axis of a part's box
STEPS = 100
RESOLUTION = 256
SCALES = 5  # the label images are compared at this many resolutions, each half the one before
RATE = 0.004  # first step, as a share of a part's size, or of half a picture for a camera
AFFINE = 0.5  # what unit strain costs if it is the same in all of a part, against the part missing all of its pixels
DEFORM = 0.5  # what it costs beyond that, against the same, for a part whose deform is 1
FRONT = 20.0  # what being hidden by the scene's whole size costs, against the same
OUTSIDE = 20.0  # what sinking into the base by the scene's whole size costs, against the same
REACH = 0.05  # a part hidden deeper than this share of the scene's size is behind something for real
MARGIN = 0.002  # how far in front, how far outside, and how far apart stacked layers are, as a share of the scene's size
LAYER = 0.012  # surfaces closer than this share of the scene's size lie on one another
FOLLOW = 12  # how many vertices away a moved surface still pulls its surroundings along
ROUNDS = 2  # how often every picture gets to put the layers in order


@dataclass
class Part:
    label: int  # the label the pictures give this part: 1 and up, 0 is the base
    verts: np.ndarray  # (N, 3) every vertex, as placed
    coarse: tuple[np.ndarray, np.ndarray]  # (n, 3) vertices and (f, 3) faces of a coarse copy, as placed
    affine: bool = True  # whether its proportions may change as a whole
    deform: float = 1.0  # how freely it deforms beyond that: it costs that many times less. 0: never
    twin: tuple[np.ndarray, float] | None = None  # plane (unit normal, offset) the part has a mirrored copy across


class Lattice:
    """Cubic B-spline control points over a box; a displacement of the points moves everything in the box."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, n: int):
        self.lo, self.size, self.n = lo, hi - lo, n
        self.knots = np.r_[[0.0] * 3, np.linspace(0.0, 1.0, n - 2), [1.0] * 3]
        rest = torch.tensor(np.convolve(self.knots[1:-1], np.ones(3) / 3, "valid"), dtype=torch.float32)
        self.gap = rest[1:] - rest[:-1]  # between the places where control points sit when nothing is deformed
        self.extent = torch.tensor(self.size, dtype=torch.float32)
        self.rest = (torch.stack(torch.meshgrid(rest, rest, rest, indexing="ij"), -1) - 0.5) * self.extent  # those places, from the box's middle

    def weights(self, x: np.ndarray) -> list[torch.Tensor]:
        """Per axis (N, n): how much each control point moves each of the points x."""
        t = np.clip((x - self.lo) / self.size, 0.0, 1.0)
        return [torch.tensor(BSpline.design_matrix(t[:, a], self.knots, 3).toarray(), dtype=torch.float32) for a in range(3)]

    @staticmethod
    def move(weights: list[torch.Tensor], u: torch.Tensor) -> torch.Tensor:
        """(N, 3) displacement of the points whose weights are given, for control displacements u (n, n, n, 3)."""
        return torch.einsum("ni,nj,nk,ijkc->nc", *weights, u)

    def strain(self, u: torch.Tensor) -> torch.Tensor:
        """The mean over the box of the squared strain (the symmetric part of the displacement's gradient)."""
        columns = []
        for a in range(3):
            shape = [1, 1, 1, 1]
            shape[a] = -1
            d = torch.diff(u, dim=a) / (self.gap.view(shape) * self.extent[a])
            for o in range(3):
                if o != a:  # to the middle of every cell
                    d = 0.5 * (d.narrow(o, 0, self.n - 1) + d.narrow(o, 1, self.n - 1))
            columns.append(d)
        grad = torch.stack(columns, -1)
        sym = 0.5 * (grad + grad.transpose(-1, -2))
        volume = self.gap.view(-1, 1, 1) * self.gap.view(1, -1, 1) * self.gap.view(1, 1, -1)  # of every cell; the box has volume one
        return ((sym * sym).sum((-1, -2)) * volume).sum()

    @staticmethod
    def linear_fit(x: np.ndarray, weights: list[torch.Tensor]) -> torch.Tensor:
        """(3, n^3) takes control displacements to the matrix that fits the displacement of the points x best."""
        each = torch.einsum("ni,nj,nk->nijk", *weights).flatten(1)
        return torch.linalg.pinv(torch.tensor(x - x.mean(0), dtype=torch.float32)) @ (each - each.mean(0))

    def affine(self, u: torch.Tensor, fit: torch.Tensor) -> torch.Tensor:
        """The control displacements of the affine part of u: the symmetric part of the matrix that fits the part's points best. (Turning is no strain.)"""
        matrix = fit @ u.flatten(0, 2)
        return self.rest @ (0.5 * (matrix + matrix.T))


class Cameras:
    """Orthographic cameras (right, up, ray, center_3d, px_per_m, img_size, effective_z_half), stacked."""

    def __init__(self, cameras: Sequence, device: str):
        stack = lambda name: torch.tensor(np.stack([getattr(c, name) for c in cameras]), dtype=torch.float32, device=device)[:, None]  # noqa: E731
        self.right, self.up, self.ray, self.centre = stack("right"), stack("up"), stack("ray"), stack("center_3d")
        self.half = torch.tensor([0.5 * c.img_size / c.px_per_m for c in cameras], dtype=torch.float32, device=device)[:, None]
        self.deep = torch.tensor([c.effective_z_half for c in cameras], dtype=torch.float32, device=device)[:, None]

    def __call__(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Points (N, 3) -> clip coordinates (V, N, 4) and depth along each camera's ray (V, N, 1)."""
        rel = v[None] - self.centre
        depth = (rel * self.ray).sum(-1)
        clip = torch.stack([(rel * self.right).sum(-1) / self.half, -(rel * self.up).sum(-1) / self.half, depth / self.deep, torch.ones_like(depth)], -1)
        return clip.contiguous(), depth[..., None].contiguous()


@torch.no_grad()
def stack(
    meshes: Sequence[tuple[np.ndarray, np.ndarray, int, bool]], base: tuple[np.ndarray, np.ndarray], cameras: Sequence, labels: np.ndarray, size: float, ctx=None, device: str = "cuda"
) -> tuple[list[np.ndarray], dict]:
    """New vertices for every mesh (vertices (N, 3), faces (F, 3), label, whether it is rigid): the
    layers lie in the order the pictures show. Also the order found (the labels of the parts that
    are not rigid, from the innermost out) and what it was found from.

    The base and the rigid parts are the ground; the other parts, called soft here, move. Along every ray of every
    picture, what lies on the part the pixel shows, or with it on the ground (all within LAYER), is
    sorted into a stack, MARGIN apart, on the ground (or LAYER under that part, where the ground is
    farther): first the other parts, in the order the pictures show them over one another most
    often, then the back faces of the part shown, then its front faces. The other parts are laid
    flat into their places, and MARGIN under the part shown if that is rigid and in front of the
    ground (which takes them into the ground, by less than MARGIN, where the rigid part lies that
    close on it); a soft part shown only comes forward where it lay deeper.
    What is next to a moved vertex on its mesh follows, less and less.
    ROUNDS times over all pictures. labels as for reshape().
    """
    ctx = ctx or dr.RasterizeCudaContext(device=device)

    def tensor(a, dtype=torch.float32):
        return torch.tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    verts, faces, kinds, graphs = [tensor(m[0]) for m in meshes], [tensor(m[1], torch.int32) for m in meshes], [m[2] for m in meshes], {}
    gives = sorted({m[2] for m in meshes if not m[3]})
    for i, (v, f) in enumerate(zip(verts, faces)):
        if kinds[i] in gives:  # vertices at one place are one vertex: seams must not open
            same = torch.unique(torch.round(v / (1e-6 * size)).long(), dim=0, return_inverse=True)[1]
            e = torch.unique(torch.sort(same[f.long()][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)[0], dim=0)
            e = torch.cat([e, e.flip(1)])
            count = int(same.max()) + 1
            graphs[i] = (same, e[:, 0], e[:, 1], count, torch.zeros(count, device=device).index_add_(0, e[:, 0], torch.ones(len(e), device=device)).clamp(min=1))
    base_v, base_f = tensor(base[0]), tensor(base[1], torch.int32)
    shows = tensor(labels, torch.long)
    height, width = shows.shape[-2:]
    margin, layer = MARGIN * size, LAYER * size

    def nearest(cam, v, f):
        clip, depth = cam(v)
        rast, _ = dr.rasterize(ctx, clip, f, resolution=[height, width])
        return torch.where(rast[0, ..., 3] > 0, dr.interpolate(depth, rast, f)[0][0, ..., 0], torch.inf)

    def at(depths, clip, row, col):
        """A map of depths at vertices' own places: between the four pixels around, where those agree with the vertex's own to within LAYER."""
        own, known = depths[row, col], torch.isfinite(depths)
        spot = clip[:, None, :, :2]
        weight = F.grid_sample(known.float()[None, None], spot, align_corners=False)[0, 0, 0]
        between = F.grid_sample(torch.where(known, depths, 0.0)[None, None], spot, align_corners=False)[0, 0, 0] / weight
        return torch.where((weight > 0.999) & ((between - own).abs() < layer), between, own)

    def looked_at(view):
        """A picture's camera and, per pixel: the part shown, how far it is, whether it is rigid and in front of the ground, the floor of its
        stack, where the stack begins, whether there is a stack, whether its floor is the ground, and which soft parts besides the part shown are in it."""
        cam, shown = Cameras(cameras[view : view + 1], device), shows[view]
        ground, front = nearest(cam, base_v, base_f), {}
        for v, f, k in zip(verts, faces, kinds):
            d = nearest(cam, v, f)
            front[k] = torch.minimum(front[k], d) if k in front else d
        top, rigid = torch.full_like(ground, torch.inf), torch.zeros_like(shown, dtype=torch.bool)
        for k, d in front.items():
            top = torch.where(shown == k, d, top)
            if k not in gives:
                ground = torch.where(shown == k, ground, torch.minimum(ground, d))
                rigid |= shown == k
        rigid &= top < ground
        floor = torch.minimum(ground, top + layer)
        begin = torch.minimum(top, floor)
        there = (shown > 0) & ((top < ground + layer) | torch.isinf(top))  # a part is shown, and it is not deep inside the ground
        on_ground = ground <= top + layer
        deep = torch.where(on_ground, floor + layer, top + margin)  # off the ground, only what lies on the part shown is in its stack
        inside = {k: there & (shown != k) & (front[k] > begin - layer) & (front[k] < deep) for k in gives}
        return cam, shown, top, rigid, floor, begin, there, on_ground, inside

    over = {a: {b: 0 for b in gives} for a in gives}  # on how many pixels a is shown with b in its stack
    for view in range(len(cameras)):
        _, shown, _, _, _, _, _, _, inside = looked_at(view)
        for a in gives:
            for b in gives:
                over[a][b] += int((inside[b] & (shown == a)).sum())
    order = sorted(gives, key=lambda a: (sum(over[a][b] > over[b][a] for b in gives), a))  # from the innermost out

    for _ in range(ROUNDS):
        for view in range(len(cameras)):
            cam, shown, top, rigid, floor, begin, there, on_ground, inside = looked_at(view)
            stacked = sum(inside.values(), torch.zeros_like(shown))
            for i, (same, src, dst, count, degree) in graphs.items():
                k, v, f = kinds[i], verts[i], faces[i].long()
                clip, depth = cam(v)
                col = ((clip[0, :, 0] * 0.5 + 0.5) * width).long().clamp(0, width - 1)
                row = ((clip[0, :, 1] * 0.5 + 0.5) * height).long().clamp(0, height - 1)
                z, lo, hi = depth[0, :, 0], at(begin, clip, row, col), at(floor, clip, row, col)
                normal = torch.zeros_like(v).index_add_(0, f.reshape(-1), torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1).repeat_interleave(3, 0))
                faces_camera = ((normal * cam.ray[0, 0]).sum(1) < 0).long()
                under = sum((inside[j] for j in order[: order.index(k) + 1]), torch.zeros_like(shown))  # how many parts up to this one are in the stack
                mine = there[row, col] & (shown[row, col] == k) & (z < lo + layer)
                other = inside[k][row, col] & (z > lo - layer) & (z < torch.where(on_ground[row, col], hi + layer, lo + margin))
                place = hi - margin * under[row, col]
                place = torch.where(rigid[row, col], torch.maximum(place, at(top, clip, row, col) + margin), place)  # a rigid part does not come forward: what lies on it goes under it
                move = torch.where(mine, (hi - margin * (stacked[row, col] + 1 + faces_camera) - z).clamp(max=0), 0.0)
                move = torch.where(other, place - z, move)
                if not bool((move != 0).any()):
                    continue

                def followed(need):
                    give = need
                    for _ in range(FOLLOW):
                        give = torch.maximum(need, torch.zeros(count, device=device).index_add_(0, src, give[dst]) / degree)
                    return give

                back = torch.zeros(count, device=device).scatter_reduce_(0, same, move.clamp(min=0), "amax", include_self=False)
                forth = torch.zeros(count, device=device).scatter_reduce_(0, same, (-move).clamp(min=0), "amax", include_self=False)
                give = torch.where(back > 0, back, torch.where(forth > 0, -forth, followed(back) - followed(forth)))  # what has to move, moves all the way
                verts[i] = v + give[same][:, None] * cam.ray[0, 0]
    return [v.cpu().numpy().astype(np.float64) for v in verts], {"order": order, "shown_over": over}


def apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(K,) how far the images a (V, K, H, W) are from the images b: the squared differences, summed, at SCALES resolutions."""
    total = 0.0
    for s in range(SCALES):
        total = total + ((a - b) ** 2).sum((0, 2, 3)) * 4**s
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return total / SCALES


def descend(params: list[torch.Tensor], cost: Callable[[int], torch.Tensor]) -> float:
    """Adam down cost(step), with steps that shrink to a tenth; leaves params where the cost was lowest.
    Returns how far that is from where they were, as a share of how far the steps could have taken them."""
    opt = torch.optim.Adam(params, lr=RATE)
    began, best, kept, reach = [p.detach().clone() for p in params], float("inf"), None, 0.0
    for step in range(STEPS + 1):
        rate = RATE * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / STEPS)))
        for g in opt.param_groups:
            g["lr"] = rate
        opt.zero_grad()
        loss = cost(step)
        if loss.item() < best:
            best, kept = loss.item(), [p.detach().clone() for p in params]
        if step < STEPS:
            loss.backward()
            opt.step()
            reach += rate
    with torch.no_grad():
        for p, k in zip(params, kept):
            p.copy_(k)
    return max(float((k - b).abs().max()) for k, b in zip(kept, began)) / reach


def aim(base: tuple[torch.Tensor, torch.Tensor], cameras: Sequence, labels: np.ndarray, ctx=None, device: str = "cuda", axes: np.ndarray | None = None) -> tuple[list, dict]:
    """The cameras, each moved and all brought to one size, to where the bare base covers the pixels the pictures give
    the base and none of those that show nothing; and what was measured on the way.

    Where a picture shows a part the base cannot be seen, so those pixels do not count. The pictures show one thing:
    one size is found for all of them, from all of them. base, labels as for reshape().
    With ``axes`` (3, 3), the directions in its columns, which the cameras must look along, the base may also
    have other proportions than in the pictures: the report's ``stretch`` says how much longer along each axis it
    should be, the size of the whole left to the cameras (and an axis no camera sees across left as it is).
    """
    ctx = ctx or dr.RasterizeCudaContext(device=device)
    verts, faces = base[0].to(device).float(), base[1].to(device).int()
    shows = torch.as_tensor(labels, device=device)
    free = F.interpolate((shows <= 0).float()[:, None], size=(RESOLUTION, RESOLUTION), mode="area")  # no part is in the way
    want = F.interpolate((shows == 0).float()[:, None], size=(RESOLUTION, RESOLUTION), mode="area")
    area, began = want.sum().clamp(min=1.0), time.perf_counter()
    size = float(np.exp(np.mean([np.log(c.px_per_m) for c in cameras])))
    clip0 = Cameras([replace(c, px_per_m=size) for c in cameras], device)(verts)[0]
    across = np.ones((len(cameras), 2, 1)) if axes is None else np.abs(np.stack([np.stack([c.right, c.up]) for c in cameras]) @ axes).round()  # which growth each picture shows to the right, and down
    across = torch.tensor(across, dtype=torch.float32)
    shifts, grown = torch.zeros(len(cameras), 2, requires_grad=True), torch.zeros(across.shape[-1], requires_grad=True)  # to the right and down, in half pictures; log

    def off(_=None):
        clip = torch.cat([clip0[..., :2] * torch.exp(across @ grown).to(device)[:, None] + shifts.to(device)[:, None], clip0[..., 2:]], -1)
        rast, _ = dr.rasterize(ctx, clip, faces, resolution=[RESOLUTION, RESOLUTION])
        there = dr.antialias((rast[..., 3:] > 0).float(), rast, clip, faces).permute(0, 3, 1, 2)
        return apart(there * free, want).sum() / area

    with torch.no_grad():
        before = off().item()
    descents = 1
    while descend([shifts, grown], off) > 0.5:  # the steps ran out under way: on from there (the cameras come from the bare base fitted to the whole subject)
        descents += 1
    grown, known = grown.detach(), across.sum((0, 1)) > 0
    even = grown[known].mean()
    size *= even.exp().item()
    out = [replace(c, px_per_m=size, center_3d=(c.center_3d + 0.5 * c.img_size / size * (down * c.up - right * c.right)).astype(np.float32))
           for c, (right, down) in zip(cameras, shifts.detach().numpy().astype(np.float64))]
    with torch.no_grad():
        return out, {"before": round(before, 4), "after": round(off().item(), 4), "px_per_m": round(size, 2), "descents": descents, "seconds": round(time.perf_counter() - began, 2),
                     "stretch": torch.where(known, grown - even, 0.0).exp().tolist()}


def mirrored(v, plane):
    normal, offset = plane
    return v - 2.0 * ((v * normal).sum(-1, keepdim=True) - offset) * normal


def turned(w: torch.Tensor) -> torch.Tensor:
    """The rotation about the axis w by its length, as a matrix."""
    zero = w.new_zeros(())
    return torch.linalg.matrix_exp(torch.stack([zero, -w[2], w[1], w[2], zero, -w[0], -w[1], w[0], zero]).view(3, 3))


def reshape(
    base: tuple[torch.Tensor, torch.Tensor],
    parts: Sequence[Part],
    cameras: Sequence,
    labels: np.ndarray,
    outside: Callable[[torch.Tensor], torch.Tensor],
    size: float,
    ctx=None,
    device: str = "cuda",
) -> tuple[list[np.ndarray], dict]:
    """New vertices for every part, and what was measured on the way.

    base: vertices (n, 3) and faces (f, 3) of the base, which stays; cameras: one per picture;
    labels: (V, H, W) what every pixel of every picture shows, -1 nothing, 0 the base, k a part;
    outside: signed distance of points (N, 3) to the base, negative inside, differentiable;
    size: the scene's size, in the same units as the vertices.
    """
    ctx = ctx or dr.RasterizeCudaContext(device=device)
    cams = Cameras(cameras, device)
    kinds = sorted({p.label for p in parts})
    column = {k: i for i, k in enumerate(kinds)}

    def tensor(a, dtype=torch.float32):
        return torch.tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    want = torch.stack([tensor(labels == k) for k in kinds], 1)  # (V, K, H, W)
    resolution = RESOLUTION
    want = F.interpolate(want, size=(resolution, resolution), mode="area")
    area = want.sum((0, 2, 3))
    shown = (area >= 1.0).float()  # a part no picture shows has nothing to match
    area = area.clamp(min=1.0)

    # The few numbers that are found live on the CPU, where arithmetic on them costs next to nothing; every step hands each part's
    # matrix, shift and control points to the device once.
    lattices, weights, fits, rest, faces, planes, centres, wholes, bends = [], [], [], [], [], [], [], [], []
    for p in parts:
        lo, hi = p.verts.min(0), p.verts.max(0)
        pad = 0.02 * float(np.linalg.norm(hi - lo))
        lat = Lattice(lo - pad, hi + pad, LATTICE)
        lattices.append(lat)
        at = lat.weights(p.coarse[0])
        weights.append([w.to(device) for w in at] if p.affine or p.deform else None)
        fits.append(Lattice.linear_fit(p.coarse[0], at))
        rest.append(tensor(p.coarse[0]))
        faces.append(tensor(p.coarse[1], torch.int32))
        planes.append(None if p.twin is None else (tensor(p.twin[0]), float(p.twin[1])))
        centres.append(tensor(0.5 * (lo + hi)))
        wholes.append(torch.zeros(7, requires_grad=True))  # turn (3), move (3, in sizes of the part), grow (1, log)
        bends.append(torch.zeros(LATTICE, LATTICE, LATTICE, 3, requires_grad=True) if p.affine or p.deform else None)
    diag = [float(np.linalg.norm(lat.size)) for lat in lattices]
    params = wholes + [x for x in bends if x is not None]

    def split(i):
        """Part i's control points' displacements, as far as its settings allow them: the affine map's, and those of the deformation that is left."""
        u = bends[i] * diag[i]
        whole = lattices[i].affine(u, fits[i])
        return whole * parts[i].affine, (u - whole) * (parts[i].deform > 0)

    def shape(i):
        """Part i's whole motion as a matrix and a shift, and its control points' displacements if its shape may change: on the device."""
        matrix = torch.exp(wholes[i][6]) * turned(wholes[i][:3]).T
        return matrix.to(device), (wholes[i][3:6] * diag[i]).to(device), None if bends[i] is None else sum(split(i)).to(device)

    def moved(i, x, w, matrix, shift, bend):
        """Where the points x of part i are now; w their weights in its lattice."""
        if bend is not None:
            x = x + Lattice.move(w, bend)
        return centres[i] + (x - centres[i]) @ matrix + shift

    # Everything that is rendered, in one list: the base, then every part and its mirrored copy.
    base_v, base_f = base[0].to(device).float(), base[1].to(device).int()
    counts, kind_of, mesh_faces, mesh_of = [len(base_v)], [-1], [base_f], []
    for i, p in enumerate(parts):
        mesh_of.append(len(counts))
        for flip in [False] + ([True] if p.twin is not None else []):
            counts.append(len(rest[i]))
            kind_of.append(column[p.label])
            mesh_faces.append(faces[i][:, [0, 2, 1]] if flip else faces[i])
    starts = np.concatenate([[0], np.cumsum(counts)])
    all_faces = torch.cat([f + int(s) for f, s in zip(mesh_faces, starts)]).contiguous()
    edges = dr.antialias_construct_topology_hash(all_faces)
    face_kind = torch.cat([torch.full((len(f),), k, device=device) for f, k in zip(mesh_faces, kind_of)])
    onehot = torch.zeros(int(starts[-1]), len(kinds), device=device)
    for m, k in enumerate(kind_of):
        if k >= 0:
            onehot[int(starts[m]) : int(starts[m + 1]), k] = 1.0
    onehot = onehot[None].expand(len(cameras), -1, -1).contiguous()
    solo = []  # per kind: its meshes' vertices among all, and their faces numbered within those
    for k in range(len(kinds)):
        members = [m for m, kk in enumerate(kind_of) if kk == k]
        offsets = np.concatenate([[0], np.cumsum([counts[m] for m in members])])
        solo.append((torch.cat([torch.arange(int(starts[m]), int(starts[m + 1]), device=device) for m in members]),
                     torch.cat([mesh_faces[m] + int(off) for m, off in zip(members, offsets)]).contiguous()))
    want_kind = F.interpolate(tensor(labels)[:, None], size=(resolution, resolution), mode="nearest")[:, 0].long()
    margin, reach = MARGIN * size, REACH * size
    price = tensor([[AFFINE, DEFORM / (p.deform or 1.0)] for p in parts])
    soft = [i for i, p in enumerate(parts) if p.deform]
    picks = [torch.linspace(0, len(rest[i]) - 1, min(len(rest[i]), 2048), device=device).long() for i in soft]
    probes = [(rest[i][pick], [w[pick] for w in weights[i]]) for i, pick in zip(soft, picks)]  # the points of every part that bends that the base is asked about

    def losses():
        meshes, shapes = [base_v], [shape(i) for i in range(len(parts))]
        for i in range(len(parts)):
            meshes.append(moved(i, rest[i], weights[i], *shapes[i]))
            if planes[i] is not None:
                meshes.append(mirrored(meshes[-1], planes[i]))
        clip, depth = cams(torch.cat(meshes))
        rast, _ = dr.rasterize(ctx, clip, all_faces, resolution=[resolution, resolution])
        hit = rast[..., 3] > 0
        seen_now = dr.interpolate(onehot, rast, all_faces)[0] * hit[..., None]
        seen_now = dr.antialias(seen_now, rast, clip, all_faces, topology_hash=edges).permute(0, 3, 1, 2)
        nearest = dr.interpolate(depth, rast, all_faces)[0][..., 0]
        front_kind = torch.where(hit, face_kind[(rast[..., 3].long() - 1).clamp(min=0)], -2)

        seen = apart(seen_now, want) / area

        front = []
        for k, (own, own_f) in enumerate(solo):
            own_rast, _ = dr.rasterize(ctx, clip[:, own], own_f, resolution=[resolution, resolution])
            hidden = (want_kind == kinds[k]) & (own_rast[..., 3] > 0) & (front_kind != k)
            behind = (dr.interpolate(depth[:, own], own_rast, own_f)[0][..., 0] - nearest + margin).clamp(min=0)
            front.append((reach * (1.0 - torch.exp(-behind / reach)) * hidden).sum() / size / area[k])

        sunk = [base_v.new_zeros(()) for _ in parts]
        if soft:  # one question to the base for all parts that bend. Where a part is, how it is turned and how large, the pictures alone decide: this only bends it.
            inside = F.relu(margin - outside(torch.cat([moved(i, x, w, shapes[i][0].detach(), shapes[i][1].detach(), shapes[i][2]) for i, (x, w) in zip(soft, probes)])))
            for i, part in zip(soft, inside.split([len(pick) for pick in picks])):
                sunk[i] = part.mean() / size
        strained = [torch.zeros(2) if bends[i] is None else torch.stack([lattices[i].strain(u) for u in split(i)]) for i in range(len(parts))]
        return seen, torch.stack(front), torch.stack(sunk), torch.stack(strained).to(device)

    def total(seen, front, sunk, strained):
        return (shown * (seen + FRONT * front)).sum() + OUTSIDE * sunk.sum() + (price * strained).sum()

    first, trace, began = [], [], time.perf_counter()

    def cost(step):
        terms = losses()
        loss = total(*terms)
        if step == 0:
            first.extend(t.detach().cpu().numpy().round(4).tolist() for t in terms)
        if step % 25 == 0:
            trace.append([round(x.item(), 4) for x in (loss, (shown * terms[0]).sum(), FRONT * (shown * terms[1]).sum(), OUTSIDE * terms[2].sum(), (price * terms[3]).sum())])
        return loss

    descend(params, cost)
    with torch.no_grad():
        last = [t.cpu().numpy().round(4).tolist() for t in losses()]
        new = [moved(i, tensor(p.verts), None if bends[i] is None else [w.to(device) for w in lattices[i].weights(p.verts)], *shape(i)).cpu().numpy() for i, p in enumerate(parts)]
        whole = [[round(float(torch.rad2deg(w[:3].norm())), 2), round(float(w[3:6].norm()), 4), round(float(w[6].exp()), 4)] for w in wholes]
    names = ("seen", "front", "sunk", "strain")
    return new, {"labels": kinds, "before": dict(zip(names, first)), "after": dict(zip(names, last)), "turned_moved_grown": whole, "trace": trace,
                 "seconds": round(time.perf_counter() - began, 2)}


def _pictures(views: dict, grounding) -> tuple[list, np.ndarray]:
    names = [vn for vn in C.CARDINAL_VIEWS if vn in views and vn in grounding.label_maps]
    return [views[vn].cam for vn in names], np.stack([grounding.label_maps[vn] for vn in names])


def aim_views(base_gpu: C.GpuMesh, views: dict, grounding, ren: C.NvDiffRenderer, device: str = "cuda", axes: np.ndarray | None = None) -> tuple[dict, dict]:
    """Stage 2b: the views, their cameras aimed at the base by the pictures' label maps (and with ``axes`` the base's proportions there, see aim())."""
    names = [vn for vn in C.CARDINAL_VIEWS if vn in views and vn in grounding.label_maps]
    labels = np.stack([np.where(grounding.label_maps[vn] > 0, grounding.label_maps[vn], np.where(views[vn].fg, 0, -1)) for vn in names])
    cams, report = aim((base_gpu.verts_proxy, base_gpu.faces_proxy), [views[vn].cam for vn in names], labels, ren.ctx, device, axes)
    return {**views, **{vn: replace(views[vn], cam=cam, **seen) for vn, cam, seen in zip(names, cams, see_base(base_gpu, cams, ren))}}, report


@torch.no_grad()
def decide_labels(posed: dict[str, Mesh], views: dict, grounding, ctx, device: str = "cuda"):
    """The grounding, every pixel that the masks of several parts claim given to one of them: to the part that is said to lie over the others, and where
    nothing is said, to the one in front there, as placed. (Parts that lie on one another cross until they are reshaped: that does not tell which is on top.
    Where a placed part does not reach such a pixel, it is taken to be as far as at the nearest one it reaches.)"""
    maps, said = {}, set(grounding.layer_edges)
    for vn, labels in grounding.label_maps.items():
        labels, open_ = labels.copy(), labels == EITHER
        if open_.any() and vn in views:
            cam, far = Cameras([views[vn].cam], device), np.full((len(grounding.part_order), int(open_.sum())), np.inf)
            for i, pid in enumerate(grounding.part_order):
                claims = grounding.parts[pid].union_masks[vn][open_]
                for over in grounding.part_order:
                    if (over, pid) in said and (pid, over) not in said:
                        claims = claims & ~grounding.parts[over].union_masks[vn][open_]
                if not claims.any():
                    continue
                depth = np.full(labels.shape, np.inf)
                for name in (pid, twin_name(pid)):
                    if name in posed:
                        clip, z = cam(torch.tensor(posed[name].vertices, dtype=torch.float32, device=device))
                        faces = torch.tensor(posed[name].faces, dtype=torch.int32, device=device)
                        rast, _ = dr.rasterize(ctx, clip, faces, resolution=list(labels.shape))
                        depth = np.minimum(depth, torch.where(rast[0, ..., 3] > 0, dr.interpolate(z, rast, faces)[0][0, ..., 0], torch.inf).cpu().numpy())
                if np.isfinite(depth).any():
                    row, col = distance_transform_edt(np.isinf(depth), return_distances=False, return_indices=True)
                    depth = depth[row, col]
                far[i] = np.where(claims, np.minimum(depth[open_], 1e9), np.inf)
            labels[open_] = far.argmin(0) + 1
        maps[vn] = labels
    return replace(grounding, label_maps=maps)


def reshape_parts(base: Mesh, base_gpu: C.GpuMesh, posed: dict[str, Mesh], poses: dict, views: dict, grounding, side: np.ndarray, ctx, affine: Mapping[str, bool],
                  deform: Mapping[str, float], device: str = "cuda") -> tuple[dict[str, Mesh], dict]:
    """Stage 4b: the posed parts, moved and reshaped, as far as each one's affine and deform allow, to the pictures' label maps; mirrored copies stay mirror images."""
    bv = base.vertices.astype(np.float32)
    middle, hull = float(0.5 * ((bv @ side).min() + (bv @ side).max())), WarpMeshBVH(bv, base.faces.astype(np.int32), device=device)
    parts = [Part(i, posed[pid].vertices, C.simplify_mesh_proxy(posed[pid], target_faces=8000), affine[pid], deform[pid],
                  (side, middle) if poses[pid].mirror_pair else None) for i, pid in enumerate(grounding.part_order, 1)]
    moved, report = reshape((base_gpu.verts_proxy, base_gpu.faces_proxy), parts, *_pictures(views, grounding), lambda x: warp_sdf(x, hull),
                            float(np.linalg.norm(bv.max(0) - bv.min(0))), ctx=ctx, device=device)
    out = {}
    for pid, v in zip(grounding.part_order, moved):
        out[pid] = replace(posed[pid], vertices=np.ascontiguousarray(v, dtype=np.float64))
        if poses[pid].mirror_pair:
            out[twin_name(pid)] = replace(C.mirror_mesh_plane(out[pid], side, middle), name=twin_name(pid))
    return out, report


def stack_parts(base: Mesh, posed: dict[str, Mesh], views: dict, grounding, ctx, rigid: Collection[str] = (), device: str = "cuda") -> tuple[dict[str, Mesh], dict]:
    """Stage 5b: the layers of the parts not named in rigid, in the order the pictures show; and that order, from the innermost part out."""
    kind = {name: (i, pid in rigid) for i, pid in enumerate(grounding.part_order, 1) for name in (pid, twin_name(pid))}
    keys = sorted(posed)
    bv = base.vertices
    stacked, report = stack([(posed[k].vertices, posed[k].faces, *kind[k]) for k in keys], (bv, base.faces), *_pictures(views, grounding),
                            float(np.linalg.norm(bv.max(0) - bv.min(0))), ctx=ctx, device=device)
    name = dict(enumerate(grounding.part_order, 1))
    report = {"order": [name[k] for k in report["order"]], "shown_over": {name[a]: {name[b]: n for b, n in row.items() if n} for a, row in report["shown_over"].items()}}
    return {k: replace(posed[k], vertices=v, attributes={**posed[k].attributes, "NORMAL": C.compute_vertex_normals_np(v.astype(np.float32), posed[k].faces).astype(np.float64)})
            for k, v in zip(keys, stacked)}, report
