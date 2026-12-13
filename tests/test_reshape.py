"""The reshape stage: what its lattice can represent exactly and what it charges for, and on small scenes what aim(), reshape() and stack() do."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from rigfit.pipeline.common import OrthoCamera  # noqa: E402
from rigfit.pipeline.reshape import LAYER, MARGIN, Lattice, Part, aim, reshape, stack  # noqa: E402

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the rasteriser needs CUDA")
PIXELS = 128
# One picture, taken along +z: x to the right, y up, the square [-0.5, 0.5] on PIXELS x PIXELS pixels. Depth is z: smaller is nearer.
CAMERA = OrthoCamera("picture", right=np.array([1.0, 0.0, 0.0]), up=np.array([0.0, 1.0, 0.0]), ray=np.array([0.0, 0.0, 1.0]), center_3d=np.zeros(3),
                     px_per_m=float(PIXELS), img_size=PIXELS, z_half=2.0)


def _sheet(x: tuple[float, float], y: tuple[float, float], z: float, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """A flat n x n grid of vertices facing the camera, at depth z."""
    gx, gy = np.meshgrid(np.linspace(*x, n), np.linspace(*y, n), indexing="ij")
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None]).ravel()
    return np.stack([gx.ravel(), gy.ravel(), np.full(n * n, z)], 1), np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]).astype(np.int32)


def _picture(*boxes: tuple[int, tuple[float, float], tuple[float, float]], around: int = 0) -> np.ndarray:
    """(1, PIXELS, PIXELS) labels: the base (or `around`) everywhere, then each (label, x range, y range) painted over it in turn."""
    centre = (np.arange(PIXELS) + 0.5) / PIXELS - 0.5
    x, y = centre[None, :], -centre[:, None]
    labels = np.full((PIXELS, PIXELS), around, dtype=np.int64)
    for label, (x0, x1), (y0, y1) in boxes:
        labels[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = label
    return labels[None]


def _lattice_and_rest_points() -> tuple[Lattice, np.ndarray]:
    lo, hi = np.array([-1.0, 0.0, 2.0]), np.array([1.0, 0.5, 5.0])
    lat = Lattice(lo, hi, 5)
    rest = np.convolve(lat.knots[1:-1], np.ones(3) / 3, "valid")
    return lat, np.stack(np.meshgrid(*[lo[a] + rest * (hi[a] - lo[a]) for a in range(3)], indexing="ij"), -1)


def test_lattice_moves_every_point_of_its_box_by_an_affine_field_exactly() -> None:
    lat, grid = _lattice_and_rest_points()
    rng = np.random.default_rng(0)
    x = np.vstack([rng.uniform(lat.lo, lat.lo + lat.size, (500, 3)), lat.lo[None], (lat.lo + lat.size)[None]])
    A, b = rng.normal(size=(3, 3)) * 0.1, np.array([0.3, -0.2, 0.1])
    moved = Lattice.move(lat.weights(x), torch.tensor(grid @ A.T + b, dtype=torch.float32)).numpy()
    assert np.allclose(moved, x @ A.T + b, atol=1e-5)


def test_strain_charges_stretch_and_shear_but_not_turning() -> None:
    lat, grid = _lattice_and_rest_points()
    A = np.random.default_rng(1).normal(size=(3, 3)) * 0.1
    sym, skew = 0.5 * (A + A.T), 0.5 * (A - A.T)
    assert float(lat.strain(torch.tensor(grid @ A.T, dtype=torch.float32))) == pytest.approx(float((sym * sym).sum()), rel=1e-4)
    assert float(lat.strain(torch.tensor(grid @ skew.T + 0.7, dtype=torch.float32))) == pytest.approx(0.0, abs=1e-9)


def test_a_part_that_never_bends_is_stretched_along_its_own_axes_and_one_that_keeps_its_proportions_only_bends() -> None:
    lat, _ = _lattice_and_rest_points()
    rng = np.random.default_rng(2)
    u = torch.tensor(rng.normal(size=(5, 5, 5, 3)) * 0.1, dtype=torch.float32)
    axes = torch.tensor(np.linalg.qr(rng.normal(size=(3, 3)))[0], dtype=torch.float32)
    x = lat.lo + lat.size * rng.uniform(size=(300, 3)) ** 3  # a part that fills its box unevenly
    weights = lat.weights(x)
    of_part = Lattice.linear_fit(x, weights)

    def field(bend: bool, stretch: bool) -> tuple[np.ndarray, np.ndarray]:
        """The matrix that fits the displacement of the part's points best, in the part's axes, and what it leaves."""
        moved = Lattice.move(weights, lat.allowed(u, bend, stretch, axes, of_part)).numpy()
        fit, *_ = np.linalg.lstsq(np.c_[x, np.ones(len(x))], moved, rcond=None)
        return axes.numpy().T @ fit[:3] @ axes.numpy(), moved - np.c_[x, np.ones(len(x))] @ fit

    linear, left = field(bend=False, stretch=True)
    assert np.abs(left).max() < 1e-5 and np.abs(linear - np.diag(np.diag(linear))).max() < 1e-5 and np.abs(linear).max() > 1e-3
    linear, left = field(bend=True, stretch=False)
    assert np.abs(linear + linear.T).max() < 1e-5 and np.abs(left).max() > 1e-2
    assert torch.equal(lat.allowed(u, True, True, axes, of_part), u)


@needs_gpu
@pytest.mark.parametrize("far", [1.0, 1.5])  # the cameras it starts from may draw the base half as large again as the pictures show it
def test_aim_finds_the_cameras_that_see_the_base_where_the_pictures_show_it_whatever_a_part_hides(far: float) -> None:
    base = tuple(map(torch.tensor, _sheet((-0.3, 0.2), (-0.25, 0.25), 0.0)))
    picture = _picture((0, (-0.3, 0.2), (-0.25, 0.25)), (1, (0.1, 0.45), (-0.1, 0.3)), around=-1)  # a part hides the base's corner and reaches beyond it
    off = [replace(CAMERA, center_3d=np.array([0.03, -0.02, 0.0]), px_per_m=PIXELS * 1.1 * far), replace(CAMERA, center_3d=np.array([-0.04, 0.03, 0.0]), px_per_m=PIXELS * 1.03 * far)]
    found, report = aim(base, off, np.concatenate([picture, picture]))
    assert report["after"] < report["before"]
    for camera in found:  # two pictures of the same thing from the same side: both cameras end where the picture was taken from
        assert camera.px_per_m == pytest.approx(PIXELS, rel=0.01)
        assert np.abs(camera.center_3d).max() < 0.5 / PIXELS  # to within half a pixel


@needs_gpu
def test_reshape_stretches_a_part_to_its_pixels_as_far_as_flex_allows_and_not_where_it_must_keep_its_proportions() -> None:
    n = 9
    plate = _sheet((-0.1, 0.1), (-0.1, 0.1), -0.05, n=n)
    picture = _picture((1, (-0.2, 0.2), (-0.1, 0.1)))  # the picture shows the plate twice as wide, and no taller

    def edges(flex: float, stretch: bool = True) -> tuple[float, float]:
        """How long the plate's edges along x and along y are afterwards."""
        (moved,), report = reshape(tuple(map(torch.tensor, _sheet((-0.5, 0.5), (-0.5, 0.5), 0.0))), [Part(1, plate[0], plate, flex, stretch)], [CAMERA], picture,
                                   outside=lambda x: torch.ones(len(x), device=x.device), size=1.0)
        assert report["after"]["seen"][0] < report["before"]["seen"][0]
        return float(np.linalg.norm(moved[n * (n - 1)] - moved[0])), float(np.linalg.norm(moved[n - 1] - moved[0]))

    (stiff_wide, stiff_tall), (loose_wide, loose_tall) = edges(0.25), edges(4.0)
    assert 1.0 < stiff_wide / stiff_tall < loose_wide / loose_tall <= 2.05
    wide, tall = edges(0.0)  # it never bends, but it is stretched
    assert 1.0 < wide / tall
    wide, tall = edges(0.0, stretch=False)
    assert wide == pytest.approx(tall, rel=1e-5) and wide > 0.2  # it has grown, and that is all


@needs_gpu
def test_reshape_bends_a_part_out_of_the_base_and_leaves_it_where_it_is() -> None:
    plate = _sheet((-0.1, 0.1), (-0.1, 0.1), 0.0, n=9)
    plate[0][:, 2] = 0.2 * plate[0][:, 0]  # tilted: one half lies in the base, which is all that is behind z = 0
    (moved,), report = reshape(tuple(map(torch.tensor, _sheet((-0.5, 0.5), (-0.5, 0.5), 0.0))), [Part(1, plate[0], plate)], [CAMERA], _picture(),  # no picture shows the plate
                               outside=lambda x: -x[:, 2], size=1.0)
    assert moved[:, 2].max() < 0.5 * plate[0][:, 2].max()  # the half that lay in the base has come up
    assert report["turned_moved_grown"][0] == [0.0, 0.0, 1.0]  # by bending alone


@needs_gpu
def test_stack_brings_a_part_in_front_where_it_is_shown_and_under_the_rigid_parts_shown_in_front_of_the_ground() -> None:
    margin, layer = MARGIN, LAYER  # the scene's size is one
    ground = _sheet((-0.5, 0.5), (-0.5, 0.5), 0.0)
    cloth = _sheet((-0.4, 0.4), (-0.4, 0.4), 0.3 * layer, n=81)  # lies just under the ground's surface
    sunk = _sheet((-0.3, -0.1), (-0.1, 0.1), 0.4 * layer)  # a rigid plate under the ground's surface
    proud = _sheet((0.1, 0.3), (-0.1, 0.1), -1.5 * margin)  # a rigid plate standing out of it, less far than the cloth's place on the ground
    close = _sheet((-0.1, 0.1), (0.2, 0.35), -0.5 * margin)  # a rigid plate lying on it, closer than the cloth is kept from what it lies on
    picture = _picture((1, (-0.4, 0.4), (-0.4, 0.4)), (2, (-0.3, -0.1), (-0.1, 0.1)), (3, (0.1, 0.3), (-0.1, 0.1)), (4, (-0.1, 0.1), (0.2, 0.35)))
    (new, _, _, _), report = stack([(*cloth, 1, False), (*sunk, 2, True), (*proud, 3, True), (*close, 4, True)], ground, [CAMERA], picture, size=1.0)

    x, y, z = new.T
    assert report["order"] == [1]
    over_proud = (np.abs(x - 0.2) < 0.07) & (np.abs(y) < 0.07)
    over_close = (np.abs(x) < 0.07) & (np.abs(y - 0.275) < 0.05)
    away = (np.abs(x) > 0.13) | (np.abs(y - 0.275) > 0.105)
    assert z[away].max() < 0.0  # the cloth has come out of the ground, also where the picture shows the plate sunk into it
    assert over_proud.any() and z[over_proud].min() > -1.5 * margin  # it lies under the plate that stands out
    assert over_close.any() and z[over_close].min() > -0.5 * margin  # and under the plate that lies close on the ground,
    assert z.max() < margin  # for which it goes into the ground, by less than it is kept from what it lies on
