"""Stages 3+4: Analytical 3D visual-hull -> 1 batched 48-rot GPU sweep -> Top-K yaw-twin Adam -> Joint polish."""
from __future__ import annotations

from dataclasses import make_dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline.calibrate import CalibratedConceptView
from rigfit.pipeline.grounding import SceneGrounding
from rigfit.pipeline.warp_bvh import WarpMeshBVH, warp_sdf

_SOFT_KW = ("cloak", "cape", "tunic", "robe", "coat", "scarf", "mantle", "caparison", "skirt", "cloth", "fabric", "boot", "hat", "hood", "dress", "shirt", "pants", "drape")
PartPose = make_dataclass("PartPose", ["name", "rotation", "scale", "translation", ("mirror_pair", bool, False), ("split_bilateral", bool, False), ("score", float, 0.0)])

def is_soft_part(name: str, prompt: str = "") -> bool:
    return any(k in f"{name} {prompt}".lower() for k in _SOFT_KW)
def _axis_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    u = C.unit(axis).astype(np.float64)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]], np.float64)
    return (np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)).astype(np.float32)
def _rotation_bank_48(B: np.ndarray | None = None, sym_ax: int = 1) -> np.ndarray:
    Bf = np.eye(3, dtype=np.float32) if B is None else B.astype(np.float32)
    side_u, c24 = Bf[:, 0], [(Bf @ R).astype(np.float32) for R in C.generate_24_cube_rotations()]
    sym_c = [R for R in c24 if abs(float(np.dot(R[:, sym_ax], side_u))) > 0.9]
    return np.stack((c24 + [(_axis_rot(side_u, a) @ R).astype(np.float32) for R in sym_c for a in (np.pi / 8.0, np.pi / 4.0, 3.0 * np.pi / 8.0)])[:48], 0)
def _col_err(col: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return (col - tgt).abs().mean(-1) + 0.85 * ((col - col.mean(-1, keepdim=True)) - (tgt - tgt.mean(-1, keepdim=True))).abs().mean(-1)
def _rsz_2d(xs: list[torch.Tensor], res: int, mode: str = "nearest") -> torch.Tensor:
    kw = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(torch.stack(xs).unsqueeze(1), (res, res), mode=mode, **kw)[:, 0]
def _rsz_rgb(xs: list[torch.Tensor], res: int) -> torch.Tensor:
    return F.interpolate(torch.stack(xs).permute(0, 3, 1, 2), (res, res), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
def _visual_hull_bbox(views: dict[str, CalibratedConceptView], masks: dict[str, np.ndarray], b_min: np.ndarray, b_max: np.ndarray, B: np.ndarray, mid_side: float, mirror: bool):
    ext, b_mid = np.maximum(b_max - b_min, 1e-3), 0.5 * (b_min + b_max)
    if not (vis := [vn for vn in C.CARDINAL_VIEWS if vn in views and vn in masks and int(masks[vn].sum()) >= 20]):
        return b_mid.astype(np.float32), (0.35 * ext).astype(np.float32), np.array([True, True, True])
    side_u, up_u, fwd_u, axis_vals = B[:, 0], B[:, 1], B[:, 2], {0: [], 1: [], 2: []}
    for vn in vis:
        cam, (ys, xs) = views[vn].cam, np.where(masks[vn])
        if mirror and vn in ("front", "back"):
            pw0 = cam.center_3d + ((xs - 0.5 * cam.img_size) / cam.px_per_m)[:, None] * cam.right[None] - ((ys - 0.5 * cam.img_size) / cam.px_per_m)[:, None] * cam.up[None]
            if (keep := (pw0 @ side_u) >= mid_side).sum() >= 15:
                xs, ys = xs[keep], ys[keep]
        (x0, x1), (y0, y1) = np.percentile(xs, [1.5, 98.5]), np.percentile(ys, [1.5, 98.5])
        c2 = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float32)
        pb = (cam.center_3d[None] + ((c2[:, 0] - 0.5 * cam.img_size) / cam.px_per_m)[:, None] * cam.right[None] - ((c2[:, 1] - 0.5 * cam.img_size) / cam.px_per_m)[:, None] * cam.up[None]) @ B
        for ax, vec in enumerate((side_u, up_u, fwd_u)):
            if abs(float(np.dot(cam.ray, vec))) < 0.35:
                axis_vals[ax].append((float(pb[:, ax].min()), float(pb[:, ax].max()), float(len(xs))))
    pmin, pmax, constr = (b_min @ B).astype(np.float32).copy(), (b_max @ B).astype(np.float32).copy(), np.zeros(3, dtype=bool)
    for ax in range(3):
        if axis_vals[ax]:
            constr[ax], strong = True, [v for v in axis_vals[ax] if v[2] >= 0.25 * max(v[2] for v in axis_vals[ax])]
            pmin[ax], pmax[ax] = min(v[0] for v in strong), max(v[1] for v in strong)
    hull_ext, hull_c = np.maximum(pmax - pmin, 0.04 * float(np.linalg.norm(ext))), (0.5 * (pmin + pmax)) @ B.T
    if not constr[0]:
        hull_c = hull_c + ((mid_side + (0.42 * float((b_max - b_min) @ np.abs(side_u)) if mirror else 0.0)) - float(np.dot(hull_c, side_u))) * side_u
    if not constr[2]:
        hull_c = hull_c + float(np.dot(b_mid - hull_c, fwd_u)) * fwd_u
    return hull_c.astype(np.float32), hull_ext.astype(np.float32), constr
def _mirror_batch(verts: torch.Tensor, faces: torch.Tensor, vcol: torch.Tensor, norms: torch.Tensor, side_t: torch.Tensor, mid_side: float):
    v_m = verts - 2.0 * ((verts * side_t[None, None]).sum(-1, keepdim=True) - mid_side) * side_t[None, None]
    n_m = norms - 2.0 * (norms * side_t[None, None]).sum(-1, keepdim=True) * side_t[None, None]
    return torch.cat([verts, v_m], 1), torch.cat([faces, faces[:, [0, 2, 1]] + verts.shape[1]], 0), torch.cat([vcol, vcol], 0), torch.cat([norms, n_m], 1)
def _solve_single_part(pid: str, pgpu: C.GpuMesh, views: dict[str, CalibratedConceptView], masks: dict[str, np.ndarray], hull_masks: dict[str, np.ndarray], occ_masks: dict[str, np.ndarray],
                       base_bvh: WarpMeshBVH, b_min: np.ndarray, b_max: np.ndarray, B: np.ndarray, mid_side: float, mirror: bool, soft: bool, ren: C.NvDiffRenderer, device: str) -> PartPose:
    vnames = [vn for vn in C.CARDINAL_VIEWS if vn in views]
    vis_v = torch.tensor([1.0 if (vn in masks and int(masks[vn].sum()) >= 20) else 0.0 for vn in vnames], device=device)
    vw = (vis_v if float(vis_v.sum()) > 0 else torch.ones(len(vnames), device=device)).view(1, len(vnames), 1, 1)
    cams, base_ext, side_t = [views[vn].cam for vn in vnames], float(np.linalg.norm(b_max - b_min)), torch.tensor(B[:, 0], device=device, dtype=torch.float32)
    hull_c, hull_ext, constr = _visual_hull_bbox(views, hull_masks, b_min, b_max, B, mid_side, mirror)
    vp, fp, vcp, nmp = pgpu.verts_proxy, pgpu.faces_proxy, pgpu.vcol_proxy, pgpu.norms_proxy
    vc_np = vp.detach().cpu().numpy()
    def _fit_st(R_arr: np.ndarray):
        s_a, t_a = np.zeros(len(R_arr), np.float32), np.zeros((len(R_arr), 3), np.float32)
        for k, Rk in enumerate(R_arr):
            proj = (vc_np @ Rk.T) @ B
            s_a[k] = float(np.exp(np.mean(np.log(np.clip(hull_ext[constr] / np.maximum(proj.max(0) - proj.min(0), 1e-4)[constr], 1e-3, 1e3)))))
            t_a[k] = hull_c - s_a[k] * ((0.5 * (proj.min(0) + proj.max(0))) @ B.T)
        return s_a, t_a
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
    sax, svals = min(pgpu.sym_axes, key=pgpu.sym_axes.get), sorted(pgpu.sym_axes.values())
    use_sym = (not mirror) and (svals[0] < 0.015) and (svals[1] > 1.35 * svals[0]) and (abs(float(np.dot(hull_c, B[:, 0])) - mid_side) < 0.14 * base_ext)
    R_bank = _rotation_bank_48(B, sax)
    s_init, t_init = _fit_st(R_bank)
    m128, o128, rgb128, bd128, sd128, gx128, gy128 = _prep(128)
    sub = torch.linspace(0, len(vp) - 1, min(len(vp), 192), device=device).long()
    with torch.no_grad():
        R_t = torch.tensor(R_bank, device=device)
        v_b, n_b = (vp[None] @ R_t.transpose(1, 2)) * torch.tensor(s_init, device=device)[:, None, None] + torch.tensor(t_init, device=device)[:, None], nmp[None] @ R_t.transpose(1, 2)
        col, alp, dep = ren.render_poses_multiview_vcol(*(_mirror_batch(v_b, fp, vcp, n_b, side_t, mid_side) if mirror else (v_b, fp, vcp, n_b)), cams, resolution=128, antialias=False)
        dice, out_p, l_col, ec = _score_vis(col, alp, alp * (dep < bd128[None] + 0.015).float(), m128, o128, rgb128, sd128, gx128, gy128, 0.004, False)
        pen_sdf = F.relu(-base_bvh.query_sdf(v_b[:, sub].reshape(-1, 3))[0]).clamp(max=0.15 * base_ext).view(len(R_bank), -1).mean(1) / max(base_ext, 1e-4)
        l_mir = F.relu(mid_side + 0.004 * base_ext - (v_b[:, sub] * side_t).sum(-1)).mean(1) / max(base_ext, 1e-4) if mirror else 0.0
        l_sym = (1.0 - (R_t[:, :, sax] * side_t[None]).sum(-1).abs()) if use_sym else 0.0
        scores = (2.1 * dice - 1.9 * l_col + 0.45 * ec - 8.0 * out_p - 0.8 * pen_sdf - 3.0 * l_mir - 0.22 * l_sym).cpu().numpy()
    def _ang(A: np.ndarray, D: np.ndarray) -> float:
        return float(np.arccos(np.clip((np.trace(A.T @ D) - 1.0) * 0.5, -1.0, 1.0)))
    cands: list[np.ndarray] = []
    for idx in np.argsort(-scores):
        if all(_ang(R_bank[idx], c) > 0.45 for c in cands):
            cands.append(R_bank[idx])
        if len(cands) == 5:
            break
    R180 = _axis_rot(B[:, 1], np.pi)
    for R_ex in [(R180 @ R).astype(np.float32) for R in list(cands[:3])]:
        if len(cands) < 8 and all(_ang(R_ex, c) > 0.30 for c in cands):
            cands.append(R_ex)
    R_cand = np.stack(cands, 0)
    s_c, t_c, K = *_fit_st(R_cand), len(R_cand)
    with torch.no_grad():
        vc_i = (vp[None] @ torch.tensor(R_cand, device=device).transpose(1, 2)) * torch.tensor(s_c, device=device)[:, None, None] + torch.tensor(t_c, device=device)[:, None]
        s_c = np.where(F.relu(-base_bvh.query_sdf(vc_i[:, sub].reshape(-1, 3))[0]).view(K, -1).mean(1).cpu().numpy() > 0.008 * base_ext, s_c * 1.18, s_c).astype(np.float32)
    m160, o160, rgb160, bd160, sd160, gx160, gy160 = _prep(160)
    R_base, d_aa, aniso = torch.tensor(R_cand, device=device), torch.zeros((K, 3), device=device, requires_grad=True), torch.zeros((K, 3), device=device, requires_grad=soft)
    log_s, trans = torch.tensor(np.log(np.clip(s_c, 1e-3, 1e3)), device=device, dtype=torch.float32, requires_grad=True), torch.tensor(t_c, device=device, requires_grad=True)
    opt, n_st, best_per, best_st = torch.optim.Adam([d_aa, log_s, trans] + ([aniso] if soft else []), lr=0.012), 60, torch.full((K,), 1e9, device=device), [t.detach().clone() for t in (d_aa, log_s, aniso, trans)]
    w_ctr = (40.0 if not constr[0] else 6.0) if use_sym else 0.0
    def _eval(da: torch.Tensor, ls: torch.Tensor, an: torch.Tensor, tr: torch.Tensor):
        Rm, sc = C.rodrigues_t(da, max_rad=0.65) @ R_base, torch.exp(ls.clamp(-4.0, 4.0)[:, None] + an.clamp(-0.14, 0.14))
        v_b, n_b = ((vp[None] * sc[:, None]) @ Rm.transpose(1, 2)) + tr[:, None], F.normalize((nmp[None] / sc[:, None]) @ Rm.transpose(1, 2), dim=-1)
        col, alp, dep = ren.render_poses_multiview_vcol(*(_mirror_batch(v_b, fp, vcp, n_b, side_t, mid_side) if mirror else (v_b, fp, vcp, n_b)), cams, resolution=160, antialias=True)
        dice, out_p, l_col, ec = _score_vis(col, alp, alp * torch.sigmoid((bd160[None] - dep) / 0.008 + 1.8), m160, o160, rgb160, sd160, gx160, gy160, 0.002, True)
        l_sdf = 24.0 * (F.relu(0.002 * base_ext - warp_sdf(v_b[:, sub].reshape(-1, 3), base_bvh).view(K, -1)).clamp(max=0.25 * base_ext) ** 2).mean(1) / (base_ext ** 2)
        l_mir = F.relu(mid_side + 0.004 * base_ext - (v_b[:, sub] * side_t).sum(-1)).mean(1) / max(base_ext, 1e-4) if mirror else torch.zeros(K, device=device)
        l_sym = (1.0 - (Rm[:, :, sax] * side_t[None]).sum(-1).abs()) if use_sym else torch.zeros(K, device=device)
        l_ctr = w_ctr * (((tr * side_t[None]).sum(-1) - mid_side) / max(base_ext, 1e-4)) ** 2
        return 1.0 - dice, 10.0 * out_p, l_col, ec, l_sdf, l_mir, l_sym, 0.8 * (an ** 2).mean(1) + 18.0 * (l_mir ** 2) + 3.0 * l_mir + 0.25 * l_sym + l_ctr
    for step in range(n_st):
        for pg in opt.param_groups:
            pg["lr"] = 0.0012 + 0.5 * (0.012 - 0.0012) * (1.0 + np.cos(np.pi * step / n_st))
        opt.zero_grad()
        l_dice, l_out, l_col, ec, l_sdf, _, _, l_reg = _eval(d_aa, log_s, aniso, trans)
        per = 2.0 * l_dice + l_out + 1.85 * l_col + 0.10 * (1.0 - ec) + l_sdf + l_reg
        per.sum().backward()
        opt.step()
        with torch.no_grad():
            if (imp := torch.isfinite(per) & (per < best_per)).any():
                best_per = torch.where(imp, per, best_per)
                for j, t in enumerate((d_aa, log_s, aniso, trans)):
                    best_st[j][imp] = t[imp]
    with torch.no_grad():
        l_dice, l_out, l_col, ec, l_sdf, l_mir, l_sym, _ = _eval(*best_st)
        rank_sc = 1.9 * l_dice + 2.4 * l_col + 0.55 * (1.0 - ec) + l_out + 0.5 * l_sdf + 4.0 * l_mir + 0.25 * l_sym
        win = int(torch.argmin(torch.where(torch.isfinite(rank_sc), rank_sc, torch.full_like(rank_sc, 1e9))).item())
    R_w = (C.rodrigues_t(best_st[0][win], max_rad=0.65) @ R_base[win]).detach().cpu().numpy().astype(np.float32)
    s_w = np.exp(float(np.clip(best_st[1][win].item(), -4.0, 4.0)) + np.clip(best_st[2][win].cpu().numpy(), -0.14, 0.14)).astype(np.float32)
    return PartPose(pid, R_w, s_w, best_st[3][win].cpu().numpy().astype(np.float32), mirror, False, float(-rank_sc[win].item()))
def solve_stages3_4(base_mesh: Mesh, base_gpu: C.GpuMesh, part_meshes: dict[str, Mesh], part_gpus: dict[str, C.GpuMesh], views: dict[str, CalibratedConceptView],
                    grounding: SceneGrounding, up: np.ndarray, fwd: np.ndarray, ren: C.NvDiffRenderer, device: str = "cuda") -> tuple[dict[str, PartPose], dict[str, Mesh]]:
    up_u, fwd_u = C.unit(up).astype(np.float32), C.unit(fwd).astype(np.float32)
    side_u = C.unit(np.cross(up_u, fwd_u)).astype(np.float32)
    B, bv = np.stack([side_u, up_u, fwd_u], axis=1).astype(np.float32), base_mesh.vertices.astype(np.float32)
    b_min, b_max = bv.min(0), bv.max(0)
    base_ext, mid_side, base_bvh = float(np.linalg.norm(b_max - b_min)), float(0.5 * ((bv @ side_u).min() + (bv @ side_u).max())), WarpMeshBVH(bv, base_mesh.faces.astype(np.int32), device=device)
    over_map = {p: {o for o, i in grounding.layer_edges if i == p and o in grounding.part_order} for p in grounding.part_order}
    for _ in range(len(grounding.part_order)):
        for p in grounding.part_order:
            for q in list(over_map[p]):
                over_map[p] |= over_map[q]
    vnames = [vn for vn in C.CARDINAL_VIEWS if vn in views]
    cams, poses, work_m, work_g, soft_map = [views[vn].cam for vn in vnames], {}, {}, {}, {}
    for p_idx, pid in enumerate(grounding.part_order, 1):
        pg = grounding.parts[pid]
        mirror, mu, gu, did_split = pg.instance_count >= 2, part_meshes[pid], part_gpus[pid], False
        if mirror and (half := C.split_disjoint_bilateral_pair(mu, gu)) is not None:
            mu, gu, did_split = half, C.build_gpu_mesh(half, pid, center=True, proxy_faces=8000, device=device), True
        work_m[pid], work_g[pid], soft_map[pid] = mu, gu, is_soft_part(pid, pg.sam_prompt)
        excl = {vn: ((grounding.label_maps[vn] == p_idx) if vn in grounding.label_maps else pg.union_masks.get(vn, np.zeros_like(views[vn].fg))) for vn in vnames}
        occ = {vn: (np.logical_or.reduce([grounding.parts[q].union_masks[vn] for q in over_map[pid] if vn in grounding.parts[q].union_masks])
                    if any(vn in grounding.parts[q].union_masks for q in over_map[pid]) else np.zeros_like(views[vn].fg)) for vn in vnames}
        hull_m = {}
        for vn in vnames:
            H, W, bm = *views[vn].fg.shape, np.zeros(views[vn].fg.shape, dtype=bool)
            for inst in (pg.boxes_raw.get(vn) or []):
                if "box_2d" in inst and len(inst["box_2d"]) == 4:
                    y0, x0, y1, x1 = inst["box_2d"]
                    bm[max(0, int(y0 * H / 1000)):min(H, int(y1 * H / 1000)), max(0, int(x0 * W / 1000)):min(W, int(x1 * W / 1000))] = True
            hull_m[vn] = excl[vn] | (occ[vn] & (pg.union_masks.get(vn, excl[vn]) | bm)) if over_map[pid] else excl[vn]
        poses[pid] = replace(_solve_single_part(pid, gu, views, excl, hull_m, occ, base_bvh, b_min, b_max, B, mid_side, mirror, soft_map[pid], ren, device), split_bilateral=did_split)

    R_J = 256
    fg_j, rgb_j = _rsz_2d([views[vn].fg_t for vn in vnames], R_J), _rsz_rgb([views[vn].rgb_t for vn in vnames], R_J)
    (gx_j, gy_j), side_t = C.sobel_xy(rgb_j), torch.tensor(side_u, device=device, dtype=torch.float32)
    ldir_j = F.normalize(-torch.stack([torch.tensor(c.ray, device=device, dtype=torch.float32) for c in cams]).view(len(cams), 1, 1, 3) * 0.85
                         + torch.stack([torch.tensor(c.up, device=device, dtype=torch.float32) for c in cams]).view(len(cams), 1, 1, 3) * 0.50, dim=-1)
    p_vars, opt_params = {}, []
    for pid in grounding.part_order:
        ps = poses[pid]
        R0, s0 = torch.tensor(ps.rotation, device=device, dtype=torch.float32), torch.tensor(ps.scale, device=device, dtype=torch.float32)
        ls0, tv0 = torch.log(s0.mean().clamp(min=1e-4)), torch.tensor(ps.translation, device=device, dtype=torch.float32)
        daa, ls, an, tv = torch.zeros(3, device=device, requires_grad=True), ls0.detach().clone().requires_grad_(True), (torch.log(s0.clamp(min=1e-4)) - ls0).detach().clone().requires_grad_(soft_map[pid]), tv0.detach().clone().requires_grad_(True)
        p_vars[pid] = (R0, daa, ls, an, tv, ls0.detach(), tv0.detach())
        opt_params.extend([daa, ls, tv] + ([an] if soft_map[pid] else []))
    opt, n_j, best_j = torch.optim.Adam(opt_params, lr=0.010), 40, 1e9
    best_snap = {pid: [t.detach().clone() for t in p_vars[pid][1:5]] for pid in grounding.part_order}
    sub_c = {pid: torch.linspace(0, len(work_g[pid].verts_proxy) - 1, min(len(work_g[pid].verts_proxy), 256), device=device).long() for pid in grounding.part_order}
    base_attr = torch.cat([base_gpu.vcol_proxy, base_gpu.norms_proxy], dim=-1)
    for step in range(n_j):
        for pg in opt.param_groups:
            pg["lr"] = 0.0015 + 0.5 * (0.010 - 0.0015) * (1.0 + np.cos(np.pi * step / n_j))
        opt.zero_grad()
        vl, fl, al, l_sdf, l_reg = [base_gpu.verts_proxy], [base_gpu.faces_proxy], [base_attr], torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        for pid in grounding.part_order:
            R0, daa, ls, an, tv, ls0, tv0 = p_vars[pid]
            g = work_g[pid]
            Rm, sc = C.rodrigues_t(daa, max_rad=0.18) @ R0, torch.exp(ls.clamp(-4.0, 4.0) + an.clamp(-0.15, 0.15))
            vp, np_ = ((g.verts_proxy * sc) @ Rm.T) + tv, F.normalize((g.norms_proxy / sc) @ Rm.T, dim=-1)
            vl.append(vp)
            fl.append(g.faces_proxy)
            al.append(torch.cat([g.vcol_proxy, np_], dim=-1))
            l_sdf = l_sdf + 12.0 * (F.relu(0.002 * base_ext - warp_sdf(vp[sub_c[pid]], base_bvh)).clamp(max=0.20 * base_ext) ** 2).mean() / (base_ext ** 2)
            l_reg = l_reg + 2.0 * (daa ** 2).mean() + 0.6 * (an ** 2).mean() + 0.5 * ((ls - ls0) ** 2) + 2.5 * ((tv - tv0) ** 2).sum() / (base_ext ** 2)
            if poses[pid].mirror_pair:
                vl.append(vp - 2.0 * ((vp * side_t).sum(-1, keepdim=True) - mid_side) * side_t[None])
                fl.append(g.faces_proxy[:, [0, 2, 1]])
                al.append(torch.cat([g.vcol_proxy, np_ - 2.0 * (np_ * side_t).sum(-1, keepdim=True) * side_t[None]], dim=-1))
                l_reg = l_reg + 16.0 * (F.relu(mid_side + 0.004 * base_ext - (vp[sub_c[pid]] * side_t).sum(-1)) ** 2).mean() / (base_ext ** 2)
        out_t, alp, _ = ren.render_joint_scene(vl, fl, al, cams, resolution=R_J, antialias=True)
        col = (out_t[..., :3] * (0.55 + 0.45 * (F.normalize(out_t[..., 3:6], dim=-1) * ldir_j).sum(-1, keepdim=True).abs())).clamp(0, 1)
        a0, (px, py) = alp[..., 0], C.sobel_xy(col)
        loss = (2.5 * (1.0 - (2.0 * (a0 * fg_j).sum() + 1.0) / (a0.sum() + fg_j.sum() + 1.0)) + 1.45 * (fg_j * _col_err(col, rgb_j)).sum() / (fg_j.sum() + 1.0)
                + 0.12 * (1.0 - C.sobel_corr(px, py, gx_j, gy_j, fg_j, unsigned=True)) + l_sdf + l_reg)
        loss.backward()
        opt.step()
        if np.isfinite(lv := float(loss.item())) and lv < best_j:
            best_j, best_snap = lv, {pid: [t.detach().clone() for t in p_vars[pid][1:5]] for pid in grounding.part_order}
    posed_meshes: dict[str, Mesh] = {}
    for pid in grounding.part_order:
        daa, ls, an, tv = best_snap[pid]
        R_f = (C.rodrigues_t(daa, max_rad=0.18) @ p_vars[pid][0]).detach().cpu().numpy().astype(np.float32)
        s_f, t_f = np.exp(float(np.clip(ls.item(), -4.0, 4.0)) + np.clip(an.cpu().numpy(), -0.15, 0.15)).astype(np.float32), tv.cpu().numpy().astype(np.float32)
        poses[pid].rotation, poses[pid].scale, poses[pid].translation = R_f, s_f, t_f
        posed_meshes[pid] = (mp := C.transform_mesh_aniso(work_m[pid], R_f, s_f, work_g[pid].mid, t_f))
        if poses[pid].mirror_pair:
            m_key = (pid[:-2] + "_r") if pid.endswith("_l") else (pid + "_r")
            posed_meshes[m_key] = replace(C.mirror_mesh_plane(mp, side_u, mid_side), name=m_key)
    return poses, posed_meshes
