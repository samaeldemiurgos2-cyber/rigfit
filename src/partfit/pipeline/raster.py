# SPDX-License-Identifier: Apache-2.0
"""Differentiable drawing of triangles, seen orthographically.

Two kernels find which triangle a pixel shows and where outlines run; the colours and all gradients are PyTorch's.
``clip`` is (B, V, 3 or more): x to the right, y down, z away from the viewer, each from -1 to 1 in the picture.
"""

import torch
import warp as wp

FAR = 1000  # an outline is sought over at most this many triangles between one pixel and the next

wp.config.quiet = True
wp.init()


def _launch(kernel, dim, inputs: list, like: torch.Tensor):
    """In order with what PyTorch does on that device."""
    inputs = [wp.from_torch(a.contiguous(), dtype=wp.vec3 if a.is_floating_point() else None) if torch.is_tensor(a) else a for a in inputs]
    wp.launch(kernel, dim=dim, inputs=inputs, device=wp.device_from_torch(like.device), stream=wp.stream_from_torch(like.device) if like.is_cuda else None)


@wp.kernel(enable_backward=False)
def _row(at: wp.array2d(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), triangle: wp.array(dtype=wp.int64), row: wp.array(dtype=wp.int64),
         nearest: wp.array3d(dtype=wp.int64)):
    """One row of pixels of one triangle. A pixel belongs to the triangle its middle is in. Two triangles that share an edge find the same
    crossing with the row, to the bit, so between them no pixel is left out and none is drawn twice."""
    i = wp.tid()
    b, f, py = int(triangle[i] // wp.int64(faces.shape[0])), int(triangle[i] % wp.int64(faces.shape[0])), int(row[i])
    width, y, half = float(nearest.shape[2]), float(py), wp.vec3(0.5, 0.5, 0.0)
    left, right, z_left, z_right = float(wp.inf), float(-wp.inf), float(0.0), float(0.0)
    for k in range(3):
        one, two = at[b, faces[f, k]] - half, at[b, faces[f, (k + 1) % 3]] - half
        top, low = wp.where(one[1] <= two[1], one, two), wp.where(one[1] <= two[1], two, one)
        if top[1] <= y and y < low[1]:
            cut = top + (y - top[1]) / (low[1] - top[1]) * (low - top)
            x, z = cut[0], cut[2]
            if x < left:
                left, z_left = x, z
            if x > right:
                right, z_right = x, z
    if not left < right:
        return
    for px in range(int(wp.ceil(wp.clamp(left, 0.0, width))), int(wp.ceil(wp.clamp(right, 0.0, width)))):
        z = z_left + (float(px) - left) / (right - left) * (z_right - z_left)
        if z >= -1.0 and z <= 1.0:
            wp.atomic_min(nearest, b, py, px, (wp.int64((z + 1.0) * 1073741824.0) << wp.int64(32)) | wp.int64(f))


@wp.func
def _seen(at: wp.vec3, start: wp.vec2, way: wp.vec2) -> wp.vec2:
    """A vertex as how far along the way and how far to its side it lies."""
    x, y = at[0] - start[0], at[1] - start[1]
    return wp.vec2(x * way[0] + y * way[1], x * way[1] - y * way[0])


@wp.func
def _meets(a: wp.vec2, b: wp.vec2) -> float:
    """How far along the way an edge crosses it, whose ends are on either side."""
    return a[0] - a[1] / (b[1] - a[1]) * (b[0] - a[0])


@wp.kernel(enable_backward=False)
def _outline(at: wp.array2d(dtype=wp.vec3), faces: wp.array2d(dtype=wp.int32), over: wp.array2d(dtype=wp.int32), nearest: wp.array3d(dtype=wp.int64),
             found: wp.array4d(dtype=wp.int32)):
    """Straight from the middle of a pixel towards the next one, to the right or down, over the nearer surface, from triangle to triangle: the edge
    where the surface ends or turns back, if that is before the next one's middle."""
    down, b, row, col = wp.tid()
    height, width = nearest.shape[1], nearest.shape[2]
    if row + down >= height or col + 1 - down >= width:
        return
    here, there = nearest[b, row, col], nearest[b, row + down, col + 1 - down]
    if (here & wp.int64(0xFFFFFFFF)) == (there & wp.int64(0xFFFFFFFF)):
        return
    f = int(wp.min(here, there) & wp.int64(0xFFFFFFFF))
    start, way, sign = wp.vec2(float(col) + 0.5, float(row) + 0.5), wp.vec2(float(1 - down), float(down)), 1
    if there < here:
        start, way, sign = start + way, -way, -1
    reach, edge, leave = float(-wp.inf), int(-1), int(-1)
    for k in range(3):
        p, q = _seen(at[b, faces[f, k]], start, way), _seen(at[b, faces[f, (k + 1) % 3]], start, way)
        if (p[1] >= 0.0) != (q[1] >= 0.0) and _meets(p, q) > reach:
            reach = _meets(p, q)
            leave = k
    edge = 3 * f + leave
    for _ in range(FAR):
        if leave < 0 or reach > 1.0:
            return
        then = over[f, leave]
        if then < 0:
            found[down, b, row, col] = sign * (edge + 1)
            return
        f = then // 3
        k = then % 3
        p, q = _seen(at[b, faces[f, k]], start, way), _seen(at[b, faces[f, (k + 1) % 3]], start, way)
        far = _seen(at[b, faces[f, (k + 2) % 3]], start, way)
        if (far[1] >= 0.0) == (p[1] >= 0.0):  # it came in between p and q, and goes out on the other side of the far corner from the one that is on its side
            leave = (k + 1) % 3
            p = far
        else:
            leave = (k + 2) % 3
            q = far
        cut = _meets(p, q)
        if cut > reach:
            reach = cut
            edge = 3 * f + leave
        elif cut < reach - 0.001:  # of a pixel: more than rounding, so it comes back
            found[down, b, row, col] = sign * (edge + 1)
            return


@torch.no_grad()
def neighbours(faces: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """(F, 3): for the edge that starts at each corner, the same edge in the triangle on its other side, as 3 * triangle + corner; -1 where there
    is none, or more than one. Vertices with the same ``points`` (V, any) are one: a mesh goes on over the seams of its texture."""
    f = torch.unique(points, dim=0, return_inverse=True)[1][faces.long()]
    edges = torch.stack([f, f.roll(-1, 1)], -1).reshape(-1, 2).sort(1)[0]
    key, order = (edges[:, 0] * len(points) + edges[:, 1]).sort()
    same = torch.cat([key.new_zeros(1, dtype=torch.bool), key[1:] == key[:-1], key.new_zeros(1, dtype=torch.bool)])  # as the one before
    pair = same[1:-1] & ~same[:-2] & ~same[2:]  # it and the next, and no third
    one, two = order[:-1][pair].int(), order[1:][pair].int()
    out = torch.full((f.numel(),), -1, dtype=torch.int32, device=f.device)
    out[one], out[two] = two, one
    return out.reshape(-1, 3)


def _across(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Drawing:
    """Triangles (F, 3) drawn in B pictures of (height, width): ``face`` (B, H, W) is the one each pixel shows, -1 where there is none."""

    def __init__(self, clip: torch.Tensor, faces: torch.Tensor, resolution: tuple[int, int]):
        self.faces, (self.height, self.width) = faces.int(), resolution
        self._at = torch.stack([(clip[..., 0] + 1.0) * (0.5 * self.width), (clip[..., 1] + 1.0) * (0.5 * self.height), clip[..., 2]], -1)  # every vertex: x and y in pixels, and z
        with torch.no_grad():
            y = (self._at[..., 1][:, self.faces.flatten()].view(-1, 3) - 0.5).ceil().clamp(0, self.height)
            first, last = y.amin(1).long(), y.amax(1).long()
            rows = last - first
            each = torch.repeat_interleave(rows)  # every row of every triangle
            row = torch.arange(len(each), device=clip.device) + (last - rows.cumsum(0))[each]
            self._nearest = torch.full((len(clip), *resolution), torch.iinfo(torch.int64).max, device=clip.device)
            _launch(_row, len(each), [self._at.detach(), self.faces, each, row, self._nearest], clip)
            there = self._nearest != torch.iinfo(torch.int64).max
            self.face = torch.where(there, self._nearest & 0xFFFFFFFF, -1)
            self._pixel = there.flatten().nonzero()[:, 0]
            self._corner = self.faces[self.face.flatten()[self._pixel]].long() + (self._pixel // (self.height * self.width) * clip.shape[1])[:, None]
            middle = torch.stack([self._pixel % self.width, self._pixel // self.width % self.height], 1) + 0.5
        p0, p1, p2 = (self._at[..., :2].flatten(0, 1)[self._corner] - middle[:, None]).unbind(1)
        parts = torch.stack([_across(p1, p2), _across(p2, p0), _across(p0, p1)], 1)
        whole = parts.sum(1, keepdim=True)
        self._share = (parts / torch.where(whole == 0, 1.0, whole)).clamp(0, 1)  # of each corner in what the pixel shows

    def of(self, values: torch.Tensor) -> torch.Tensor:
        """(B, H, W, C): the vertices' values (B, V, C) as the pixels show them, 0 where there is nothing."""
        mixed = (values.reshape(-1, values.shape[-1])[self._corner] * self._share[..., None]).sum(1)
        return mixed.new_zeros(self.face.numel(), mixed.shape[1]).index_copy(0, self._pixel, mixed).reshape(*self.face.shape, -1)

    @property
    def depth(self) -> torch.Tensor:
        """(B, H, W): the z of what each pixel shows, 0 where there is nothing."""
        return self.of(self._at[..., 2:])[..., 0]

    def smooth(self, picture: torch.Tensor, over: torch.Tensor) -> torch.Tensor:
        """The picture (B, H, W, C) with every pixel at an outline mixed with the one beyond it, by how far the outline reaches: that moves with
        the vertices, so a loss can pull on outlines. ``over`` is neighbours() of the mesh."""
        with torch.no_grad():
            found = torch.zeros((2, *self.face.shape), dtype=torch.int32, device=picture.device)
            _launch(_outline, found.shape, [self._at.detach(), self.faces, over, self._nearest, found], picture)
            at = found.flatten().nonzero()[:, 0]
            edge, (down, one) = found.flatten()[at].long(), (at // self.face.numel(), at % self.face.numel())
            two, first, edge = one + torch.where(down == 1, self.width, 1), edge > 0, edge.abs() - 1
            near, far = torch.where(first, one, two), torch.where(first, two, one)
            ends = self.faces[edge // 3].long().gather(1, torch.stack([edge % 3, (edge + 1) % 3], 1)) + (one // (self.height * self.width) * self._at.shape[1])[:, None]
            middle = torch.stack([near % self.width, near // self.width % self.height], 1) + 0.5
            way = torch.stack([1 - down, down], 1) * torch.where(first, 1, -1)[:, None]
        a, b = (self._at[..., :2].flatten(0, 1)[ends] - middle[:, None]).unbind(1)
        along = b - a
        cross = _across(way, along)
        reach = (_across(a, along) / cross).clamp(0, 1) - 0.5  # how far beyond the border of the two pixels the outline is
        part = (cross.square() / along.square().sum(1)).detach()  # outlines are met going right and going down: each counts by how squarely it meets them, together 1
        flat, inside = picture.flatten(0, 2), reach < 0
        to, other = torch.where(inside, near, far), torch.where(inside, far, near)
        return flat.index_add(0, to, (part * reach.abs())[:, None] * (flat[other] - flat[to])).reshape(picture.shape)
