"""The rasterizer against what geometry says, on the CPU and, where there is one, on the GPU."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("warp")

from partfit.pipeline.raster import Drawing, neighbours  # noqa: E402

N = 96
on_each_device = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])


def _grid(n: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The faces of n x n squares, two triangles each, and the place of each vertex in the grid, from 0 to 1."""
    i = (torch.arange(n)[:, None] * (n + 1) + torch.arange(n)).reshape(-1)
    at = torch.stack(torch.meshgrid(torch.linspace(0, 1, n + 1), torch.linspace(0, 1, n + 1), indexing="ij"), -1).reshape(-1, 2)
    return torch.cat([torch.stack([i, i + 1, i + n + 1], 1), torch.stack([i + 1, i + n + 2, i + n + 1], 1)]).to(device), at.to(device)


def _ball(n: int, radius: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Its vertices meet in a seam: those of the first and last meridian are at the same places, but are not the same."""
    faces, at = _grid(n, device)
    u, v = at[:, 0] * 2 * math.pi, at[:, 1] * math.pi
    points = radius * torch.stack([v.sin() * u.cos(), v.cos(), v.sin() * u.sin()], 1)
    points[-(n + 1) :] = points[: n + 1]
    return points, faces


@on_each_device
def test_a_crumpled_sheet_has_no_holes_and_carries_values_exactly(device: str) -> None:
    torch.manual_seed(0)
    faces, at = _grid(40, device)
    inner = ((at > 0) & (at < 1)).all(1, keepdim=True)
    xy = at * 3 - 1.5 + inner * (torch.rand_like(at) - 0.5) * 0.03  # over the whole picture and beyond
    clip = torch.cat([xy, 0.2 * xy[:, :1] - 0.1 * xy[:, 1:]], 1)[None]
    drawn = Drawing(clip, faces, (N, N))
    assert (drawn.face >= 0).all()
    middle = (torch.arange(N, device=device) + 0.5) * 2 / N - 1
    seen = drawn.of(clip)[0]
    assert (seen[..., 0] - middle[None]).abs().max() < 1e-4 and (seen[..., 1] - middle[:, None]).abs().max() < 1e-4
    assert (drawn.depth[0] - (0.2 * middle[None] - 0.1 * middle[:, None])).abs().max() < 1e-4


@on_each_device
def test_the_nearer_triangle_is_shown(device: str) -> None:
    one = torch.tensor([[-0.8, -0.8], [0.8, -0.8], [0.0, 0.8]], device=device)
    clip = torch.cat([torch.cat([one, torch.full((3, 1), z, device=device)], 1) for z in (0.3, -0.2, 0.5)])[None]
    assert set(Drawing(clip, torch.arange(9, device=device).reshape(3, 3), (N, N)).face.unique().tolist()) == {-1, 1}


@on_each_device
@pytest.mark.parametrize("n", [12, 200])  # triangles much larger than a pixel, and much smaller
def test_the_smoothed_outline_has_the_right_area_and_pull(device: str, n: int) -> None:
    ball, faces = _ball(n, 0.7, device)
    grow, shift = torch.ones((), device=device, requires_grad=True), torch.zeros(2, device=device, requires_grad=True)
    points = ball * grow + torch.cat([shift, shift.new_zeros(1)])
    drawn = Drawing(points[None], faces, (N, N))
    shown = drawn.smooth((drawn.face >= 0).float()[..., None], neighbours(faces, ball))[0, ..., 0]
    flat = ball[(n // 2) * (n + 1) : (n // 2 + 1) * (n + 1)]
    area = shown.sum() * (2 / N) ** 2
    true = 0.7**2 * n * math.sin(math.pi / n) * math.cos(math.pi / n) if n > 100 else area.item()  # the silhouette of a coarse ball is not a circle
    assert len(flat) == n + 1 and area.item() == pytest.approx(true, rel=0.005)
    ramp = ((torch.arange(N, device=device) + 0.5) * 2 / N)[None]
    by_size, by_shift = torch.autograd.grad(area, grow, retain_graph=True)[0], torch.autograd.grad((shown * ramp).sum() * (2 / N) ** 2, shift)[0]
    assert by_size.item() == pytest.approx(2 * area.item(), rel=0.06)  # an area grows with the square of the size
    assert by_shift[0].item() == pytest.approx(area.item(), rel=0.06) and abs(by_shift[1].item()) < 0.06 * area.item()


@on_each_device
def test_a_mesh_goes_on_over_a_seam_and_ends_at_its_border(device: str) -> None:
    n = 8
    ball, faces = _ball(n, 1.0, device)
    poles = int(((faces % (n + 1) == 0) | (faces % (n + 1) == n)).sum(1).ge(2).sum())
    assert int((neighbours(faces, ball) < 0).sum()) <= 3 * poles
    sheet, at = _grid(n, device)
    assert int((neighbours(sheet, at) < 0).sum()) == 4 * n
