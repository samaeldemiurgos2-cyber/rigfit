"""Focused unit tests for the Nuclear Minimalist RigFit pipeline (no heavy bloat deps)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from rigfit.core.types import Mesh


def _require_torch() -> None:
    pytest.importorskip("torch")


def test_zero_banned_external_dependencies_across_src() -> None:
    """Verify ZERO imports of removed heavyweight dependencies anywhere in src/rigfit/."""
    banned = {"cv2", "huggingface_hub", "ipctk", "fast_simplification", "fal_client", "google"}  # timm is back: features.py; so is transformers: segment.py, only where no hosted SAM is set up
    src_root = Path(__file__).resolve().parent.parent / "src" / "rigfit"
    found: list[tuple[str, str]] = []
    for p in src_root.rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in banned:
                        found.append((top, p.relative_to(src_root).as_posix()))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in banned:
                    found.append((top, p.relative_to(src_root).as_posix()))
    assert not found, f"Banned dependencies imported: {found}"


def test_cardinal_cameras_right_handed_and_projection_consistent() -> None:
    _require_torch()
    import torch

    from rigfit.pipeline.common import OrthoCamera, build_cardinal_axes

    rng = np.random.default_rng(123)
    pts = rng.uniform(-0.8, 0.8, size=(32, 3)).astype(np.float32)
    for up, fwd in [
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ]:
        axes = build_cardinal_axes(up, fwd)
        for vn, (right, up_v, ray) in axes.items():
            basis = np.column_stack([right, up_v, -ray])
            assert abs(float(np.linalg.det(basis)) - 1.0) < 1e-6
            assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-6)
            cam = OrthoCamera(vn, right, up_v, ray, np.array([0.1, -0.2, 0.3]), px_per_m=240.0, img_size=512)
            uv_px = cam.world_to_px(pts)
            clip = cam.world_to_clip(torch.tensor(pts, dtype=torch.float32)).numpy()
            assert np.allclose(uv_px[:, 0], (clip[:, 0] + 1.0) * 0.5 * cam.img_size, atol=1e-4)
            assert np.allclose(uv_px[:, 1], (clip[:, 1] + 1.0) * 0.5 * cam.img_size, atol=1e-4)


def test_pure_scipy_foreground_mask_and_numpy_proxy_simplification() -> None:
    _require_torch()
    from rigfit.pipeline.common import extract_foreground_mask, simplify_mesh_proxy

    # Border-connected gray studio background with centered colored object + tiny speckle
    img = np.full((64, 64, 3), 240, dtype=np.uint8)
    img[18:46, 20:44] = np.array([180, 40, 30], dtype=np.uint8)
    img[2, 2] = np.array([0, 0, 0], dtype=np.uint8)
    fg = extract_foreground_mask(img)
    assert fg[32, 32]
    assert not fg[0, 0]
    assert not fg[2, 2]
    assert abs(int(fg.sum()) - 28 * 24) <= 2

    # Grid mesh with 2000 faces simplifies cleanly below target_faces without fast_simplification
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, 33), np.linspace(0.0, 1.0, 33))
    verts = np.column_stack([xs.ravel(), ys.ravel(), 0.1 * np.sin(xs.ravel() * 6.0)])
    faces = []
    for r in range(32):
        for c in range(32):
            i = r * 33 + c
            faces.extend([[i, i + 1, i + 34], [i, i + 34, i + 33]])
    mesh = Mesh(name="grid", vertices=verts, faces=np.array(faces, dtype=np.int32))
    vp, fp = simplify_mesh_proxy(mesh, target_faces=300)
    assert 16 <= len(fp) < len(mesh.faces)
    assert vp.shape[1] == 3 and fp.max() < len(vp)


def test_transform_mesh_aniso_tangent_and_scene_normalization() -> None:
    _require_torch()
    from rigfit.pipeline.common import (
        CANONICAL_BASE_DIAG,
        compute_scene_normalization,
        transform_mesh_aniso,
    )

    s2 = 1.0 / np.sqrt(2.0)
    v = np.array([[0, 0, 0], [1, -1, 0], [0, 0, 1]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    n0 = np.tile([s2, s2, 0.0], (3, 1)).astype(np.float64)
    t0 = np.tile([s2, -s2, 0.0, 1.0], (3, 1)).astype(np.float64)
    m = Mesh(name="tilt", vertices=v, faces=f, attributes={"NORMAL": n0, "TANGENT": t0})
    m2 = transform_mesh_aniso(m, np.eye(3), np.array([3.0, 0.5, 1.0]), np.zeros(3), np.zeros(3))
    n_out, t_out = m2.attributes["NORMAL"][0], m2.attributes["TANGENT"][0, :3]
    assert np.allclose(n_out, np.array([1.0 / 3.0, 2.0, 0.0]) / np.hypot(1.0 / 3.0, 2.0), atol=1e-5)
    assert np.allclose(t_out, np.array([3.0, -0.5, 0.0]) / np.hypot(3.0, 0.5), atol=1e-5)
    assert abs(float(np.dot(n_out, t_out))) < 1e-6

    big = Mesh(name="big", vertices=v * 50.0 + np.array([10.0, -20.0, 5.0]), faces=f)
    norm = compute_scene_normalization(big)
    bn = norm.normalize_mesh(big)
    assert abs(float(np.linalg.norm(bn.vertices.max(0) - bn.vertices.min(0))) - CANONICAL_BASE_DIAG) < 1e-5
    assert np.allclose(norm.denormalize_mesh(bn).vertices, big.vertices, atol=1e-6)


def test_rotations_and_stage5_topo_order_and_uv_welding() -> None:
    _require_torch()
    from rigfit.pipeline.deform import _topological_order, _weld_and_adj
    from rigfit.pipeline.solve_pose import _rotations

    rots = _rotations(576)
    assert np.allclose(rots @ rots.transpose(0, 2, 1), np.eye(3), atol=1e-5) and np.allclose(np.linalg.det(rots), 1.0, atol=1e-5)
    any_way = np.linalg.qr(np.random.default_rng(0).normal(size=(200, 3, 3)))[0]
    any_way *= np.linalg.det(any_way)[:, None, None]  # a turned part is never mirrored
    turn = np.arccos(np.clip((np.einsum("aij,bij->ab", any_way, rots) - 1.0) / 2.0, -1.0, 1.0))
    assert turn.min(1).max() < np.radians(30)  # whichever way round a part is given, one of them is near

    order = _topological_order(["cloak", "cuirass", "tunic", "boot_l"], [("cloak", "cuirass"), ("cloak", "tunic"), ("cuirass", "tunic")])
    assert order.index("tunic") < order.index("cuirass") < order.index("cloak")

    # Two triangles sharing a UV seam (duplicated vertices at identical 3D coords) weld cleanly into 4 unique vertices
    v_dup = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    f_dup = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    uv, inv, _src, _dst, _deg, edges = _weld_and_adj(v_dup, f_dup)
    assert len(uv) == 4 and len(inv) == 6 and len(edges) == 5


def test_ways_round_are_half_turns_that_fill_the_same_box() -> None:
    _require_torch()
    import torch

    from rigfit.pipeline.solve_pose import _ways_round

    torch.manual_seed(0)
    verts = torch.rand(400, 3, dtype=torch.float64) * torch.tensor([1.0, 2.0, 0.5]) + torch.tensor([0.3, -0.2, 0.7])  # a box away from the origin
    R = torch.linalg.qr(torch.randn(3, 3, 3, dtype=torch.float64)).Q
    R, scale, shift = R * torch.linalg.det(R)[:, None, None], torch.rand(3, 3, dtype=torch.float64) + 0.5, torch.randn(3, 3, dtype=torch.float64)
    turned, shifted = _ways_round(R, scale, shift, 0.5 * (verts.min(0).values + verts.max(0).values))
    assert turned.shape == (12, 3, 3) and shifted.shape == (12, 3)
    for k in range(3):
        boxes = []
        for j in range(4):
            own = ((verts * scale[k]) @ turned[4 * k + j].T + shifted[4 * k + j] - shift[k]) @ R[k]  # in the frame of the pose as it was
            boxes.append(torch.cat([own.min(0).values, own.max(0).values]))
            angle = torch.rad2deg(torch.arccos(((torch.trace(R[k].T @ turned[4 * k + j]) - 1.0) / 2.0).clamp(-1.0, 1.0)))
            assert abs(float(angle) - (0.0 if j == 0 else 180.0)) < 1e-4 and abs(float(torch.linalg.det(turned[4 * k + j])) - 1.0) < 1e-9
        assert torch.allclose(turned[4 * k], R[k]) and torch.allclose(shifted[4 * k], shift[k])
        assert all(torch.allclose(b, boxes[0], atol=1e-9) for b in boxes[1:])


def test_rodrigues_t_exact_gradient_at_zero_and_sobel_corr_edge_cases() -> None:
    _require_torch()
    import torch

    from rigfit.pipeline.common import rodrigues_t, sobel_corr

    # Taylor-safe rodrigues_t must match exact dR/d(aa)|_{aa=0} = K(e_i) (no zero-gradient clamp deadzone)
    aa = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    R = rodrigues_t(aa, max_rad=0.65)
    assert torch.allclose(R, torch.eye(3, dtype=torch.float64), atol=1e-7)
    (R[2, 1] - R[1, 2]).backward()
    assert torch.allclose(aa.grad, torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64), atol=1e-4)

    # Signed vs unsigned sobel_corr and zero-weight NaN safety
    gx = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    gy = torch.zeros_like(gx)
    w_one, w_zero = torch.ones_like(gx), torch.zeros_like(gx)
    assert float(sobel_corr(gx, gy, -gx, gy, w_one, unsigned=False)) < -0.99
    assert float(sobel_corr(gx, gy, -gx, gy, w_one, unsigned=True)) > 0.99
    assert torch.isfinite(sobel_corr(gx, gy, gx, gy, w_zero, unsigned=False))


def test_analytical_ortho_visual_hull_bbox_recovers_3d_box() -> None:
    _require_torch()
    from rigfit.pipeline.calibrate import CalibratedConceptView
    from rigfit.pipeline.common import OrthoCamera, build_cardinal_axes
    from rigfit.pipeline.solve_pose import _visual_hull_bbox

    up, fwd = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
    axes = build_cardinal_axes(up, fwd)
    B = np.stack([axes["front"][0], up, fwd], axis=1).astype(np.float32)
    b_min, b_max = np.array([-1.0, -1.0, -1.0], np.float32), np.array([1.0, 1.0, 1.0], np.float32)
    lo_gt, hi_gt = np.array([-0.2, 0.1, -0.3]), np.array([0.4, 0.5, 0.6])
    corners = np.array([[x, y, z] for x in (lo_gt[0], hi_gt[0]) for y in (lo_gt[1], hi_gt[1]) for z in (lo_gt[2], hi_gt[2])])
    views, masks = {}, {}
    for vn in ("front", "left"):
        cam = OrthoCamera(vn, axes[vn][0], axes[vn][1], axes[vn][2], np.zeros(3, np.float32), px_per_m=100.0, img_size=256)
        uv = cam.world_to_px(corners)
        m = np.zeros((256, 256), dtype=bool)
        m[int(round(uv[:, 1].min())):int(round(uv[:, 1].max())) + 1, int(round(uv[:, 0].min())):int(round(uv[:, 0].max())) + 1] = True
        views[vn] = CalibratedConceptView(vn, np.zeros((256, 256, 3), np.uint8), None, m, None, None, None, cam, None, None, None)
        masks[vn] = m
    hc, he, constr = _visual_hull_bbox(views, masks, b_min, b_max, B, mid_side=0.0)
    assert bool(constr.all())
    assert np.allclose(hc, 0.5 * (lo_gt + hi_gt), atol=0.03)
    assert np.allclose(he, (hi_gt - lo_gt) @ np.abs(B), atol=0.04)


def test_models_are_coloured_by_every_material_and_however_few_triangles_they_have() -> None:
    _require_torch()
    import io

    from PIL import Image

    from rigfit.core.types import Material, Texture
    from rigfit.pipeline import common as C

    picture, png = Image.new("RGB", (64, 64), (255, 0, 0)), io.BytesIO()
    picture.paste((0, 255, 0), (32, 0, 64, 64))
    picture.save(png, "PNG")
    half_red = Material({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}, (Texture(png.getvalue(), "image/png"),))
    blue = Material({"pbrMetallicRoughness": {"baseColorFactor": [0, 0, 1, 1]}})
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0]], dtype=float)
    mesh = Mesh(v, np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]]), attributes={"TEXCOORD_0": np.float32([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [0, 0], [0, 0]]) * 0.999},
                materials=(half_red, blue), material_ids=np.array([0, 0, 1]))
    gpu = C.build_gpu_mesh(mesh, "m", device="cpu")
    x, colour = gpu.verts_full.numpy()[:, 0] + gpu.mid[0], gpu.vcol_full.numpy()
    for lo, hi, right in ((0.0, 0.45, (1, 0, 0)), (0.55, 1.0, (0, 1, 0)), (2.0, 3.0, (0, 0, 1))):
        assert np.allclose(colour[(x >= lo) & (x <= hi)], right, atol=0.02)


def test_the_base_is_found_wherever_it_stands_in_a_picture() -> None:
    _require_torch()
    import torch
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    from rigfit.pipeline.calibrate import _everywhere
    from rigfit.pipeline.common import sobel_xy

    R, rng = 64, np.random.default_rng(0)
    colour = gaussian_filter(rng.random((R, R, 3)), (2, 2, 0)).astype(np.float32)
    on = np.zeros((R, R), np.float32)
    on[20:44, 24:40] = 1.0
    drawn, moved = colour * on[..., None], [(-17, 9), (15, -20)]
    shown, there = (np.stack([np.roll(a, m, (0, 1)) for m in moved]) for a in (drawn, on))
    sdf = np.stack([distance_transform_edt(m == 0) - distance_transform_edt(m) for m in there]).astype(np.float32) / R
    rgb, fg = torch.tensor(shown), torch.tensor(there)
    at = _everywhere(torch.tensor(drawn).expand(2, -1, -1, -1), torch.tensor(on).expand(2, -1, -1), rgb, fg, torch.tensor(sdf), *sobel_xy(rgb)).flatten(1).argmax(1)
    assert [((int(a) // 128 + 64) % 128 - 64, (int(a) % 128 + 64) % 128 - 64) for a in at] == moved


def test_a_part_may_not_hide_beyond_the_picture_unless_the_subject_goes_on_there() -> None:
    _require_torch()
    import torch

    from rigfit.pipeline.common import OrthoCamera
    from rigfit.pipeline.solve_pose import _beyond

    cam = OrthoCamera("front", np.float32([1, 0, 0]), np.float32([0, 1, 0]), np.float32([0, 0, -1]), np.zeros(3, np.float32), px_per_m=32.0, img_size=64)  # it sees x and y from -1 to 1
    points = torch.tensor([[[0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]], [[-2.0, 0.0, 0.0]]])  # in the picture, beyond its right edge, beyond its left edge
    outside = torch.ones(1, 64, 64)
    outside[:, :, :32] = -1.0  # the subject fills the left half, and is cut off by the left edge
    assert torch.allclose(_beyond(points, [cam], outside), torch.tensor([0.0, 0.5, 0.0]))
