"""Stages 3+4: Analytical 3D visual-hull -> a batched GPU sweep over rotations spread evenly -> Adam on the best, different ones -> the candidate that fits the part's pixels and looks like the pictures there."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import make_dataclass

import numpy as np
import torch
import torch.nn.functional as F

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline.calibrate import CalibratedConceptView, paper
from rigfit.pipeline.features import resemblance
from rigfit.pipeline.grounding import SceneGrounding
from rigfit.pipeline.warp_bvh import WarpMeshBVH, warp_sdf

PartPose = make_dataclass("PartPose", ["name", "rotation", "scale", "translation", ("score", float, 0.0)])

def _rotations(n: int) -> np.ndarray:
    """(n, 3, 3) spread evenly over all rotations: super-Fibonacci spirals (Alexa, CVPR 2022)."""
    s = np.arange(n) + 0.5
    r, q, a, b = np.sqrt(s / n), np.sqrt(1 - s / n), 2 * np.pi * s / 2**0.5, 2 * np.pi * s / 1.533751168755204288118041
    x, y, z, w = r * np.sin(a), r * np.cos(a), q * np.sin(b), q * np.cos(b)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(n, 3, 3).astype(np.float32)
def _ways_round(R: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, middle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """K poses of a part (x -> (x * scale) @ R.T + shift), each as it is and turned half round about each of the part's own axes through `middle`, the
    middle of its box: (4K, 3, 3) rotations and (4K, 3) shifts, the four ways of a pose next to one another. All four fill the same box."""
    ways = R.new_tensor([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])  # each turn, as the diagonal of its matrix
    turned = R[:, None] * ways[None, :, None]
    back = (((middle * scale)[:, None] * (ways - 1.0))[:, :, None] @ turned.transpose(2, 3))[:, :, 0]  # puts the middle of the box back where it was
    return turned.flatten(0, 1), (shift[:, None] + back).flatten(0, 1)
def _col_err(col: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return (col - tgt).abs().mean(-1) + 0.85 * ((col - col.mean(-1, keepdim=True)) - (tgt - tgt.mean(-1, keepdim=True))).abs().mean(-1)
def _rsz_2d(xs: list[torch.Tensor], res: int, mode: str = "nearest") -> torch.Tensor:
    kw = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(torch.stack(xs).unsqueeze(1), (res, res), mode=mode, **kw)[:, 0]
def _rsz_rgb(xs: list[torch.Tensor], res: int) -> torch.Tensor:
    return F.interpolate(torch.stack(xs).permute(0, 3, 1, 2), (res, res), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
def _beyond(points: torch.Tensor, cams: list[C.OrthoCamera], outside: torch.Tensor) -> torch.Tensor:
    """(K,) how far K sets of points (K, N, 3) lie beyond the pictures' frames on average, in widths of a picture. A picture goes on as it is at its edge: where
    the subject itself is cut off there, `outside` (V, H, W) not being positive, it may well go on."""
    far = points.new_zeros(len(points))
    for cam, sdf in zip(cams, outside):
        at = cam.world_to_clip(points)[..., :2]
        edge = F.grid_sample(sdf[None, None], at.clamp(-1.0, 1.0)[None], padding_mode="border", align_corners=False)[0, 0]
        far = far + (0.5 * F.relu(at.abs() - 1.0).sum(-1) * (edge > 0)).mean(1)
    return far / len(cams)
def _visual_hull_bbox(views: dict[str, CalibratedConceptView], masks: dict[str, np.ndarray], b_min: np.ndarray, b_max: np.ndarray, B: np.ndarray, mid_side: float):
    ext, b_mid = np.maximum(b_max - b_min, 1e-3), 0.5 * (b_min + b_max)
    if not (vis := [vn for vn in C.CARDINAL_VIEWS if vn in views and vn in masks and int(masks[vn].sum()) >= 20]):
        return b_mid.astype(np.float32), (0.35 * ext).astype(np.float32), np.array([True, True, True])
    side_u, up_u, fwd_u, axis_vals = B[:, 0], B[:, 1], B[:, 2], {0: [], 1: [], 2: []}
    for vn in vis:
        cam, (ys, xs) = views[vn].cam, np.where(masks[vn])
        (x0, x1), (y0, y1) = np.percentile(xs, [1.5, 98.5]), np.percentile(ys, [1.5, 98.5])
        c2 = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float32)
        pb = (cam.center_3d[None] + ((c2[:, 0] - 0.5 * cam.img_size) / cam.px_per_m)[:, None] * cam.right[None] - ((c2[:, 1] - 0.5 * cam.img_size) / cam.px_per_m)[:, None] * cam.up[None]) @ B
        for ax, vec in enumerate((side_u, up_u, fwd_u)):
            if abs(float(np.dot(cam.ray, vec))) < 0.35:
                axis_vals[ax].append((float(pb[:, ax].min()), float(pb[:, ax].max())))
    pmin, pmax, constr = (b_min @ B).astype(np.float32).copy(), (b_max @ B).astype(np.float32).copy(), np.zeros(3, dtype=bool)
    for ax in range(3):
        if axis_vals[ax]:
            constr[ax], pmin[ax], pmax[ax] = True, min(v[0] for v in axis_vals[ax]), max(v[1] for v in axis_vals[ax])
    hull_ext, hull_c = np.maximum(pmax - pmin, 0.04 * float(np.linalg.norm(ext))), (0.5 * (pmin + pmax)) @ B.T
    if not constr[0]:
        hull_c = hull_c + (mid_side - float(np.dot(hull_c, side_u))) * side_u
    if not constr[2]:
        hull_c = hull_c + float(np.dot(b_mid - hull_c, fwd_u)) * fwd_u
    return hull_c.astype(np.float32), hull_ext.astype(np.float32), constr
def _solve_single_part(pid: str, pgpu: C.GpuMesh, views: dict[str, CalibratedConceptView], masks: dict[str, np.ndarray], hull_masks: dict[str, np.ndarray], occ_masks: dict[str, np.ndarray],
                       base_bvh: WarpMeshBVH, b_min: np.ndarray, b_max: np.ndarray, B: np.ndarray, mid_side: float, soft: bool, ren: C.NvDiffRenderer, coarse: C.NvDiffRenderer, device: str) -> PartPose:
    vnames = [vn for vn in C.CARDINAL_VIEWS if vn in views]
    vis_v = torch.tensor([1.0 if (vn in masks and int(masks[vn].sum()) >= 20) else 0.0 for vn in vnames], device=device)
    vw = (vis_v if float(vis_v.sum()) > 0 else torch.ones(len(vnames), device=device)).view(1, len(vnames), 1, 1)
    cams, base_ext = [views[vn].cam for vn in vnames], float(np.linalg.norm(b_max - b_min))
    hull_c, hull_ext, constr = _visual_hull_bbox(views, hull_masks, b_min, b_max, B, mid_side)
    vp, fp, vcp, nmp = pgpu.verts_proxy, pgpu.faces_proxy, pgpu.vcol_proxy, pgpu.norms_proxy
    def _starts(rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every rotation in two sizes, in the middle of what is seen of the part: as large as its sides are seen on average, right if all of it is seen;
        and as large as the side seen best, since being hidden only makes a side look shorter."""
        proj = vp @ torch.tensor(rotations.transpose(0, 2, 1) @ B, device=device)
        lo, hi = (a.cpu().numpy() for a in (proj.amin(1), proj.amax(1)))
        sides = np.clip(hull_ext[constr] / np.maximum(hi - lo, 1e-4)[:, constr], 1e-3, 1e3)
        sizes = np.stack([np.exp(np.log(sides).mean(1)), sides.max(1)], 1).ravel()
        return tuple(a.astype(np.float32) for a in (np.repeat(rotations, 2, 0), sizes, hull_c - sizes[:, None] * np.repeat(0.5 * (lo + hi) @ B.T, 2, 0)))
    def _prep(res: int):
        rt = _rsz_rgb([views[vn].rgb_t for vn in vnames], res)
        return (_rsz_2d([torch.tensor(masks[vn].astype(np.float32), device=device) for vn in vnames], res),
                _rsz_2d([torch.tensor(occ_masks[vn].astype(np.float32), device=device) for vn in vnames], res), rt,
                _rsz_2d([views[vn].base_depth for vn in vnames], res), _rsz_2d([views[vn].sdf_out_t / float(views[vn].rgb.shape[0]) for vn in vnames], res, "bilinear"), *C.sobel_xy(rt))
    def _score_vis(col: torch.Tensor, alp: torch.Tensor, vis_a: torch.Tensor, mt: torch.Tensor, ot: torch.Tensor, rgbt: torch.Tensor, sdt: torch.Tensor, gxt: torch.Tensor, gyt: torch.Tensor, out_m: float, detach_ec: bool):
        me = mt[None]
        inter, fp_e = (vis_a * me * vw).sum((1, 2, 3)), (vis_a * (1.0 - me) * (1.0 - 0.96 * ot[None]) * vw).sum((1, 2, 3))
        dice, wr = (2.0 * inter + 1.0) / (inter + fp_e + (me * vw).sum((1, 2, 3)) + 1.0), vis_a * me * vw
        out_p, l_col = (alp * F.relu(sdt[None] + out_m)).sum((1, 2, 3)) / (alp.sum((1, 2, 3)) + 1.0), (wr * _col_err(col, rgbt[None])).sum((1, 2, 3)) / (wr.sum((1, 2, 3)) + 1.0)
        px, py = C.sobel_xy(col.reshape(-1, col.shape[2], col.shape[3], 3))
        ec = C.sobel_corr(px.view_as(alp), py.view_as(alp), gxt[None], gyt[None], wr.detach() if detach_ec else wr, (1, 2, 3), unsigned=True)
        return dice, out_p, l_col, ec
    R_bank, s_init, t_init = _starts(_rotations(576))
    torch.cuda.empty_cache()  # the sweep needs gigabytes for a moment, outside torch: not on top of what the last part left in torch's cache
    m128, o128, rgb128, bd128, sd128, gx128, gy128 = _prep(128)
    sub = torch.linspace(0, len(vp) - 1, min(len(vp), 192), device=device).long()
    with torch.no_grad():
        scores = []
        for R_t, s_t, t_t in zip(*(torch.tensor(a, device=device).split(48) for a in (R_bank, s_init, t_init))):
            v_b, n_b = (vp[None] @ R_t.transpose(1, 2)) * s_t[:, None, None] + t_t[:, None], nmp[None] @ R_t.transpose(1, 2)
            col, alp, dep = coarse.render_poses_multiview_vcol(v_b, fp, vcp, n_b, cams, resolution=128, antialias=False)
            dice, out_p, l_col, ec = _score_vis(col, alp, alp * (dep < bd128[None] + 0.015).float(), m128, o128, rgb128, sd128, gx128, gy128, 0.004, False)
            out_p = out_p + _beyond(v_b[:, sub], cams, sd128)
            pen_sdf = F.relu(-base_bvh.query_sdf(v_b[:, sub].reshape(-1, 3))[0]).clamp(max=0.15 * base_ext).view(len(R_t), -1).mean(1) / max(base_ext, 1e-4)
            scores.append(2.1 * dice - 1.9 * l_col + 0.45 * ec - 8.0 * out_p - 0.8 * pen_sdf)
        scores = torch.cat(scores).cpu().numpy()
    cands: list[int] = []
    turn = np.arccos(np.clip((np.einsum("aij,bij->ab", R_bank, R_bank) - 1.0) * 0.5, -1.0, 1.0))  # by what angle one rotation differs from another
    for idx in np.argsort(-scores):
        if len(cands) < 12 and (turn[idx, cands] > 0.45).all():
            cands.append(idx)
    R_cand, s_c, t_c, K = R_bank[cands], s_init[cands], t_init[cands], len(cands)
    m160, o160, rgb160, bd160, sd160, gx160, gy160 = _prep(160)
    R_base, d_aa, aniso = torch.tensor(R_cand, device=device), torch.zeros((K, 3), device=device, requires_grad=True), torch.zeros((K, 3), device=device, requires_grad=soft)
    log_s, trans = torch.tensor(np.log(np.clip(s_c, 1e-3, 1e3)), device=device, dtype=torch.float32, requires_grad=True), torch.tensor(t_c, device=device, requires_grad=True)
    opt, n_st, best_per, best_st = torch.optim.Adam([d_aa, log_s, trans] + ([aniso] if soft else []), lr=0.012), 60, torch.full((K,), 1e9, device=device), [t.detach().clone() for t in (d_aa, log_s, aniso, trans)]
    def _eval(da: torch.Tensor, ls: torch.Tensor, an: torch.Tensor, tr: torch.Tensor, Rb: torch.Tensor = R_base):
        Rm, sc = C.rodrigues_t(da, max_rad=0.65) @ Rb, torch.exp(ls.clamp(-4.0, 4.0)[:, None] + an.clamp(-0.14, 0.14))
        v_b, n_b = ((vp[None] * sc[:, None]) @ Rm.transpose(1, 2)) + tr[:, None], F.normalize((nmp[None] / sc[:, None]) @ Rm.transpose(1, 2), dim=-1)
        col, alp, dep = coarse.render_poses_multiview_vcol(v_b, fp, vcp, n_b, cams, resolution=160, antialias=True)
        dice, out_p, l_col, ec = _score_vis(col, alp, alp * torch.sigmoid((bd160[None] - dep) / 0.008 + 1.8), m160, o160, rgb160, sd160, gx160, gy160, 0.002, True)
        out_p = out_p + _beyond(v_b[:, sub], cams, sd160)
        l_sdf = 24.0 * (F.relu(0.002 * base_ext - warp_sdf(v_b[:, sub].reshape(-1, 3), base_bvh).view(len(Rb), -1)).clamp(max=0.25 * base_ext) ** 2).mean(1) / (base_ext ** 2)
        return 1.0 - dice, 10.0 * out_p, l_col, ec, l_sdf, 0.8 * (an ** 2).mean(1)
    for step in range(n_st):
        for pg in opt.param_groups:
            pg["lr"] = 0.0012 + 0.5 * (0.012 - 0.0012) * (1.0 + np.cos(np.pi * step / n_st))
        opt.zero_grad()
        l_dice, l_out, l_col, ec, l_sdf, l_reg = _eval(d_aa, log_s, aniso, trans)
        per = 2.0 * l_dice + l_out + 1.85 * l_col + 0.10 * (1.0 - ec) + l_sdf + l_reg
        per.sum().backward()
        opt.step()
        with torch.no_grad():
            if (imp := torch.isfinite(per) & (per < best_per)).any():
                best_per = torch.where(imp, per, best_per)
                for j, t in enumerate((d_aa, log_s, aniso, trans)):
                    best_st[j][imp] = t[imp]
    # Outlines tell where a part is and how large, not which way round: what is drawn on it tells that. Turned half round about one of its own axes a
    # part fills the same box, so every fitted candidate is tried all four ways round where it stands. Each is drawn in full detail over the base, and
    # the one taken both overlaps the part's pixels and looks like the pictures there: the product of the two shares is highest for it.
    with torch.no_grad():
        ls, an = best_st[1].repeat_interleave(4, 0), best_st[2].repeat_interleave(4, 0)
        sc = torch.exp(ls.clamp(-4.0, 4.0)[:, None] + an.clamp(-0.14, 0.14))
        Rm, tr = _ways_round(C.rodrigues_t(best_st[0], max_rad=0.65) @ R_base, sc[::4], best_st[3], 0.5 * (pgpu.verts_full.min(0).values + pgpu.verts_full.max(0).values))
        fit = torch.cat([1.0 - _eval(torch.zeros_like(some[2]), *some)[0] for some in zip(*(x.split(K) for x in (ls, an, tr, Rm)))])  # the overlap of outlines; K at a time, as in the solve
        pictures = torch.stack([views[vn].rgb_t for vn in vnames])
        base_there, base_depth = torch.stack([torch.tensor(views[vn].base_alpha, device=device) for vn in vnames]), torch.stack([views[vn].base_depth for vn in vnames])
        ground = torch.where(base_there[..., None], torch.stack([torch.tensor(views[vn].base_rgb, device=device) for vn in vnames]).float() / 255.0, paper(pictures)[:, None, None])
        scenes = []
        for k in range(len(Rm)):
            geo = (((pgpu.verts_full * sc[k]) @ Rm[k].T + tr[k])[None], pgpu.faces_full, pgpu.vcol_full, F.normalize((pgpu.norms_full / sc[k]) @ Rm[k].T, dim=-1)[None])
            col, alp, dep = ren.render_poses_multiview_vcol(*geo, cams, resolution=pictures.shape[1], antialias=False)
            scenes.append(torch.where(((alp[0] > 0.5) & (dep[0] < base_depth))[..., None], col[0], ground))
        seen = vis_v > 0
        looks = fit * resemblance(pictures[seen], torch.stack([torch.tensor(masks[vn], device=device) for vn in vnames])[seen], torch.stack(scenes)[:, seen])
        win = int(torch.argmax(looks))  # where no picture shows the part, the candidate the sweep ranked first
    R_w = Rm[win].cpu().numpy().astype(np.float32)
    return PartPose(pid, R_w, sc[win].cpu().numpy().astype(np.float32), tr[win].cpu().numpy().astype(np.float32), float(looks[win]))
def solve_stages3_4(base_mesh: Mesh, part_meshes: dict[str, Mesh], part_gpus: dict[str, C.GpuMesh], views: dict[str, CalibratedConceptView],
                    grounding: SceneGrounding, up: np.ndarray, fwd: np.ndarray, ren: C.NvDiffRenderer, affine: Mapping[str, bool], device: str = "cuda") -> tuple[dict[str, PartPose], dict[str, Mesh]]:
    """The parts posed to the views. One whose ``affine`` is off keeps its proportions; any other may be sized along each of its axes on its own."""
    up_u, fwd_u = C.unit(up).astype(np.float32), C.unit(fwd).astype(np.float32)
    side_u = C.unit(np.cross(up_u, fwd_u)).astype(np.float32)
    B, bv = np.stack([side_u, up_u, fwd_u], axis=1).astype(np.float32), base_mesh.vertices.astype(np.float32)
    b_min, b_max = bv.min(0), bv.max(0)
    mid_side, base_bvh = float(0.5 * ((bv @ side_u).min() + (bv @ side_u).max())), WarpMeshBVH(bv, base_mesh.faces.astype(np.int32), device=device)
    vnames = [vn for vn in C.CARDINAL_VIEWS if vn in views]
    # nvdiffrast keeps room for the most triangles it ever drew, for every picture drawn at once: the hundreds of small pictures of the search get a renderer that never draws a model in full detail
    poses, coarse = {}, C.NvDiffRenderer(device=device)
    for p_idx, pid in enumerate(grounding.part_order, 1):
        pg = grounding.parts[pid]
        excl = {vn: grounding.label_maps[vn] == p_idx for vn in vnames}
        occ = {vn: (grounding.label_maps[vn] > 0) & ~excl[vn] for vn in vnames}  # any other part may hide this one
        hull_m = {}
        for vn in vnames:
            (H, W), bm = views[vn].fg.shape, np.zeros(views[vn].fg.shape, dtype=bool)
            if box := pg.boxes.get(vn):
                y0, x0, y1, x1 = box
                bm[max(0, int(y0 * H / 1000)):min(H, int(y1 * H / 1000)), max(0, int(x0 * W / 1000)):min(W, int(x1 * W / 1000))] = True
            hull_m[vn] = excl[vn] | (occ[vn] & (pg.masks[vn] | bm))
        poses[pid] = _solve_single_part(pid, part_gpus[pid], views, excl, hull_m, occ, base_bvh, b_min, b_max, B, mid_side, affine[pid], ren, coarse, device)
    return poses, {pid: C.transform_mesh_aniso(part_meshes[pid], p.rotation, p.scale, part_gpus[pid].mid, p.translation) for pid, p in poses.items()}
