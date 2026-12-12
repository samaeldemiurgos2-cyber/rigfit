"""Stage 5: Pure WarpMeshBVH 0%-distortion rigid Sim(3) micro-seat + exact crossing-guarded soft SDF."""
from __future__ import annotations

from dataclasses import make_dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline.crossings import count_intermesh_crossings
from rigfit.pipeline.flex import DEFAULT_FLEX, validate_flex
from rigfit.pipeline.grounding import SceneGrounding
from rigfit.pipeline.solve_pose import is_soft_part
from rigfit.pipeline.warp_bvh import WarpMeshBVH, warp_sdf

ContactDeformResult = make_dataclass("ContactDeformResult", ["deformed_parts", "report"])

def _topological_order(part_names: list[str], layer_edges: list[tuple[str, str]]) -> list[str]:
    deps, order, rem = {p: {i for o, i in layer_edges if o == p and i in part_names and i != p} for p in part_names}, [], list(part_names)
    while rem:
        order.append(pick := next((p for p in rem if not (deps[p] - set(order))), rem[0]))
        rem.remove(pick)
    return order
def _weld_and_adj(verts: np.ndarray, faces: np.ndarray):
    _, first, inv = np.unique(np.round(verts * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    uv, uf = verts[first].astype(np.float32), inv[faces]
    e0, e1 = np.concatenate([uf[:, 0], uf[:, 1], uf[:, 2]]), np.concatenate([uf[:, 1], uf[:, 2], uf[:, 0]])
    a, b = np.minimum(e0, e1), np.maximum(e0, e1)
    edges = np.unique(np.stack([a[a != b], b[a != b]], 1), axis=0)
    src, dst = torch.tensor(np.concatenate([edges[:, 0], edges[:, 1]]), dtype=torch.long), torch.tensor(np.concatenate([edges[:, 1], edges[:, 0]]), dtype=torch.long)
    return uv, inv, src, dst, torch.zeros(len(uv), dtype=torch.float32).index_add_(0, src, torch.ones_like(src, dtype=torch.float32)).clamp(min=1.0).unsqueeze(1), edges
def _taubin(d: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, deg: torch.Tensor, iters: int = 2) -> torch.Tensor:
    for _ in range(iters):
        for w in (0.45, -0.47):
            d = d + w * (torch.zeros_like(d).index_add_(0, src, d[dst]) / deg - d)
    return d
def _hit_tris_raymarch(mesh: Mesh, other_bvh: WarpMeshBVH, device: str) -> tuple[np.ndarray, np.ndarray]:
    v, f, empty = mesh.vertices, mesh.faces, (np.empty(0, np.int64), np.empty(0, np.int64))
    if not len(f):
        return empty
    tv = v[f]
    cen, rad, mg = tv.mean(1), np.linalg.norm(tv - tv.mean(1)[:, None], axis=2).max(1), max(1e-4 * float(other_bvh.diag), 1e-5)
    if not len(nf := np.where(other_bvh.query_unsigned(torch.tensor(cen.astype(np.float32), device=device), max_dist=max(2.5 * other_bvh.diag, float(rad.max()) + mg + 1.0))[0].cpu().numpy() <= rad + mg)[0]):
        return empty
    fn = f[nf]
    v0 = torch.tensor(v[np.concatenate([fn[:, 0], fn[:, 1], fn[:, 2]])].astype(np.float32), device=device)
    seg = torch.tensor(v[np.concatenate([fn[:, 1], fn[:, 2], fn[:, 0]])].astype(np.float32), device=device) - v0
    elen = torch.linalg.norm(seg, dim=-1)
    if not len(idx_e := torch.where(elen > 1e-7)[0]):
        return empty
    ro, rd, el, eps = v0[idx_e], seg[idx_e] / elen[idx_e].unsqueeze(-1), elen[idx_e], 1e-4
    t_cur, active, hit_se, hit_of = torch.full_like(el, -eps), torch.arange(len(idx_e), device=device), [], []
    for _ in range(12):
        rem = (el[active] + eps) - t_cur[active]
        active, rem_k = active[keep := rem > 1e-6], rem[keep]
        if not len(active):
            break
        th, fh, _ = other_bvh.raycast(ro[active] + t_cur[active].unsqueeze(-1) * rd[active], rd[active], max_t=float(rem_k.max().item()))
        if not bool((got := (fh >= 0) & (th <= rem_k)).any()):
            break
        active = active[got]
        hit_se.append(idx_e[active])
        hit_of.append(fh[got])
        t_cur[active] = t_cur[active] + th[got] + 2e-5
    return (np.unique(nf[torch.cat(hit_se).cpu().numpy() % len(nf)]).astype(np.int64), np.unique(torch.cat(hit_of).cpu().numpy()).astype(np.int64)) if hit_se else empty
def _pair_x(ma: Mesh, ba: WarpMeshBVH, mb: Mesh, bb: WarpMeshBVH, device: str) -> int:
    if not len(ma.faces) or not len(mb.faces) or np.any(np.maximum(ma.vertices.min(0), mb.vertices.min(0)) - 1e-4 > np.minimum(ma.vertices.max(0), mb.vertices.max(0)) + 1e-4):
        return 0
    (sfa, ofb), (sfb, ofa) = _hit_tris_raymarch(ma, bb, device), _hit_tris_raymarch(mb, ba, device)
    ka, kb = np.unique(np.concatenate([sfa, ofa])), np.unique(np.concatenate([sfb, ofb]))
    if not len(ka) or not len(kb):
        return 0
    def _sub(m: Mesh, keep: np.ndarray) -> Mesh:
        uv, inv = np.unique(m.faces[keep].ravel(), return_inverse=True)
        return Mesh(np.ascontiguousarray(m.vertices[uv], dtype=np.float64), inv.reshape(-1, 3).astype(np.int32), m.name)
    return count_intermesh_crossings(_sub(ma, ka), _sub(mb, kb))[0]
def _audit_x(bm: Mesh, pms: list[Mesh], bb: WarpMeshBVH, pbs: list[WarpMeshBVH], device: str) -> tuple[dict[str, int], int]:
    res = {f"base<->{m.name}": _pair_x(bm, bb, m, b, device) for m, b in zip(pms, pbs)}
    res.update({f"{pms[i].name}<->{pms[j].name}": _pair_x(pms[i], pbs[i], pms[j], pbs[j], device) for i in range(len(pms)) for j in range(i + 1, len(pms))})
    return res, sum(res.values())
def _gpu_edge_hits(vp: torch.Tensor, e0: torch.Tensor, e1: torch.Tensor, bvhs: list[WarpMeshBVH]) -> tuple[int, torch.Tensor]:
    seg = vp[e1] - vp[e0]
    elen, hit = torch.linalg.norm(seg, dim=-1), torch.zeros(len(e0), device=vp.device, dtype=torch.bool)
    if not bool((valid := elen > 1e-6).any()):
        return 0, hit
    ro, rd, elv = vp[e0[valid]], seg[valid] / elen[valid].unsqueeze(-1), elen[valid]
    mt, hv = float(elv.max().item()), torch.zeros(len(elv), device=vp.device, dtype=torch.bool)
    for ob in bvhs:
        th, fh, _ = ob.raycast(ro, rd, max_t=mt)
        hv |= (fh >= 0) & (th > 1e-5) & (th < elv - 1e-5)
    hit[valid] = hv
    return int(hv.sum().item()), hit
def _query_pen(vp: torch.Tensor, base_bvh: WarpMeshBVH, inner_bvhs: list[WarpMeshBVH], clr: float, base_ext: float):
    sd, cp, nrm = base_bvh.query_sdf(vp)
    diff = vp - cp
    dn = torch.linalg.norm(diff, dim=-1, keepdim=True)
    out_d = F.normalize(torch.where((sd.unsqueeze(-1) < -1e-4 * base_ext) & (dn > 1e-6), -diff / dn.clamp(min=1e-6), nrm), dim=-1)
    pen = F.relu(clr - sd)
    push = pen.clamp(max=0.015 * base_ext).unsqueeze(-1) * out_d
    for ib in inner_bvhs:
        to, fo, _ = ib.raycast(vp, out_d, max_t=float(0.055 * base_ext))
        if bool((ho := fo >= 0).any()) and len(idx := torch.where(ho)[0]):
            if len(idx := idx[(base_bvh.query_sdf(vp[idx] + to[idx].unsqueeze(-1) * out_d[idx])[2] * out_d[idx]).sum(-1) > 0.25]) and bool((upd := (pi := to[idx] + clr) > pen[idx]).any()):
                pen[idx[upd]], push[idx[upd]] = pi[upd], pi[upd].clamp(max=0.015 * base_ext).unsqueeze(-1) * out_d[idx[upd]]
        ti, fi, _ = ib.raycast(vp, -out_d, max_t=clr)
        if bool((hi := (fi >= 0) & (~ho)).any()) and bool((upd := (pi := F.relu(clr - ti[idx := torch.where(hi)[0]])) > pen[idx]).any()):
            pen[idx[upd]], push[idx[upd]] = pi[upd], pi[upd].unsqueeze(-1) * out_d[idx[upd]]
    return pen, push, out_d
def _rigid_micro_seat(v0: torch.Tensor, e0: torch.Tensor, e1: torch.Tensor, base_bvh: WarpMeshBVH, inner_bvhs: list[WarpMeshBVH], clr: float, base_ext: float):
    obs, c, vr = [base_bvh, *inner_bvhs], v0.mean(0), v0 - v0.mean(0)
    with torch.no_grad():
        c0, hit0 = _gpu_edge_hits(v0, e0, e1, obs)
        if c0 == 0:
            return np.eye(3, dtype=np.float32), 1.0, np.zeros(3, dtype=np.float32)
        pen, _, out_d = _query_pen(v0, base_bvh, inner_bvhs, clr, base_ext)
        if not bool((bm := pen > 1e-5 * base_ext).any()):
            bm = torch.zeros(len(v0), device=v0.device, dtype=torch.bool).scatter_(0, torch.unique(torch.cat([e0[hit0], e1[hit0]])), True)
        nm, best_c, best_p = F.normalize(out_d[bm].mean(0), dim=-1), c0, (np.eye(3, dtype=np.float32), 1.0, np.zeros(3, dtype=np.float32))
        for sc in (1.0, 1.015, 1.03, 1.05, 1.075):
            for sh in (0.0, 0.005, 0.012, 0.022):
                if (cnt := _gpu_edge_hits(vr * sc + c + (dt_t := (sh * base_ext) * nm), e0, e1, obs)[0]) < best_c:
                    best_c, best_p = cnt, (np.eye(3, dtype=np.float32), sc, dt_t.cpu().numpy())
    vr_s = vr[torch.linspace(0, len(v0) - 1, min(len(v0), 1536), device=v0.device).long()]
    rot, ls, dt = torch.zeros(3, device=v0.device, requires_grad=True), torch.zeros(1, device=v0.device, requires_grad=True), torch.zeros(3, device=v0.device, requires_grad=True)
    opt = torch.optim.Adam([rot, ls, dt], lr=0.008)
    for step in range(28):
        opt.zero_grad()
        R, s, dtc = C.rodrigues_t(rot, max_rad=0.06), torch.exp(ls.clamp(-0.02, 0.075)), dt.clamp(-0.028 * base_ext, 0.028 * base_ext)
        vp = (vr_s @ R.T) * s + c + dtc
        loss = (F.relu(clr - warp_sdf(vp, base_bvh)) ** 2).mean() / (base_ext ** 2) * 180.0
        for ib in inner_bvhs:
            with torch.no_grad():
                no = base_bvh.query_sdf(vp)[2]
                to, fo, _ = ib.raycast(vp, no, max_t=float(0.055 * base_ext))
                if len(hi := torch.where(fo >= 0)[0]):
                    ph = vp.detach()[hi] + to[hi].unsqueeze(-1) * no[hi]
                    sm = (base_bvh.query_sdf(ph)[2] * no[hi]).sum(-1) > 0.25
                    hi, ph, nh = hi[sm], ph[sm], no[hi][sm]
            if len(hi):
                loss = loss + (F.relu(clr - ((vp[hi] - ph) * nh).sum(-1)) ** 2).sum() / max(len(vp), 1) / (base_ext ** 2) * 160.0
        (loss + 25.0 * (dtc ** 2).sum() / (base_ext ** 2) + 30.0 * (ls ** 2).sum() + 60.0 * (rot ** 2).sum()).backward()
        opt.step()
        if step in (6, 13, 20, 27):
            with torch.no_grad():
                Re, se, dte = C.rodrigues_t(rot, max_rad=0.06), float(torch.exp(ls.clamp(-0.02, 0.075)).item()), dt.clamp(-0.028 * base_ext, 0.028 * base_ext)
                if (cnt := _gpu_edge_hits((vr @ Re.T) * se + c + dte, e0, e1, obs)[0]) < best_c:
                    best_c, best_p = cnt, (Re.cpu().numpy(), se, dte.cpu().numpy())
    return best_p
def _deform_one(mesh: Mesh, init_bvh: WarpMeshBVH, base_x0: int, base_mesh: Mesh, base_bvh: WarpMeshBVH, inner_pairs: list[tuple[Mesh, WarpMeshBVH]],
                outer_bvhs: list[WarpMeshBVH], soft: bool, flex: float, base_ext: float, side_clamp: tuple[np.ndarray, float, float] | None, device: str) -> Mesh:
    clr, v_np = float((0.0032 if soft else 0.0022) * base_ext), mesh.vertices.astype(np.float32)
    uv, inv, src, dst, deg, edges = _weld_and_adj(v_np, mesh.faces)
    src, dst, deg, e0_t, e1_t, v0 = src.to(device), dst.to(device), deg.to(device), torch.tensor(edges[:, 0], device=device), torch.tensor(edges[:, 1], device=device), torch.tensor(uv, device=device)
    inner_bvhs, gate_pairs = [b for _, b in inner_pairs], [(base_mesh, base_bvh), *inner_pairs]
    x0 = base_x0 + sum(_pair_x(mesh, init_bvh, om, ob, device) for om, ob in inner_pairs)
    def _exact_x(vc: np.ndarray) -> int:
        mc, bc = Mesh(np.ascontiguousarray(vc, dtype=np.float64), mesh.faces, mesh.name), WarpMeshBVH(vc.astype(np.float32), mesh.faces.astype(np.int32), device=device)
        return sum(_pair_x(mc, bc, om, ob, device) for om, ob in gate_pairs)
    if not soft:
        Rm, sm, dtm = _rigid_micro_seat(v0, e0_t, e1_t, base_bvh, inner_bvhs, clr, base_ext)
        vc = (((v_np - uv.mean(0)) @ Rm.T) * sm + uv.mean(0) + dtm).astype(np.float64)
        v_new = vc if (np.max(np.abs(vc - v_np)) > 1e-6 and _exact_x(vc) < x0) else mesh.vertices.copy()
    else:
        obs, disp = [base_bvh, *inner_bvhs], torch.zeros((len(uv), 3), device=device, dtype=torch.float32)
        max_d, side_t = float(((0.018 if outer_bvhs else 0.048) * flex) * base_ext), (torch.tensor(side_clamp[0], device=device, dtype=torch.float32) if side_clamp else None)
        def _cap(vp: torch.Tensor, push: torch.Tensor, out_d: torch.Tensor) -> torch.Tensor:
            if not outer_bvhs:
                return push
            pn = torch.linalg.norm(push, dim=-1)
            for ob in outer_bvhs:
                to, fo, _ = ob.raycast(vp, out_d, max_t=float(0.035 * base_ext))
                if bool((ho := fo >= 0).any()):
                    pn[ho] = torch.minimum(pn[ho], F.relu(to[ho] - clr))
            return pn.unsqueeze(-1) * out_d
        def _cl(d: torch.Tensor) -> torch.Tensor:
            dn = torch.linalg.norm(d, dim=-1, keepdim=True)
            d = torch.where(dn > max_d, d * (max_d / dn.clamp(min=1e-6)), d)
            return d + (side_clamp[2] * F.relu(0.0025 * base_ext - side_clamp[2] * (((v0 + d) * side_t).sum(-1) - side_clamp[1]))).unsqueeze(-1) * side_t[None] if side_clamp else d
        with torch.no_grad():
            disp = _cl(disp)
            best_c, best_disp = _gpu_edge_hits(v0 + disp, e0_t, e1_t, obs)[0], disp.clone()
            for it in range(14):
                pen, push, out_d = _query_pen(v0 + disp, base_bvh, inner_bvhs, clr, base_ext)
                if float(pen.max()) < 1e-5 * base_ext and best_c == 0:
                    break
                disp = _cl(_taubin(disp + (0.70 if it < 12 else 0.90) * _cap(v0 + disp, push, out_d), src, dst, deg, 2))
                if (cnt := _gpu_edge_hits(v0 + disp, e0_t, e1_t, obs)[0]) < best_c:
                    best_c, best_disp = cnt, disp.clone()
            disp = best_disp.clone()
            for _ in range(6):
                cnt, hit = _gpu_edge_hits(v0 + disp, e0_t, e1_t, obs)
                if cnt == 0:
                    break
                bv = torch.unique(torch.cat([e0_t[hit], e1_t[hit]]))
                _, pb, ob = _query_pen((v0 + disp)[bv], base_bvh, inner_bvhs, clr + 0.002 * base_ext, base_ext)
                disp[bv] = disp[bv] + _cap((v0 + disp)[bv], torch.where(torch.linalg.norm(pb, dim=-1, keepdim=True) > 0.0012 * base_ext, 0.85 * pb, 0.0022 * base_ext * ob), ob)
                disp = _cl(_taubin(disp, src, dst, deg, 1))
                if (cnt2 := _gpu_edge_hits(v0 + disp, e0_t, e1_t, obs)[0]) < best_c:
                    best_c, best_disp = cnt2, disp.clone()
        best_x, v_new = x0, mesh.vertices.copy()
        for alpha in (1.0, 0.5):
            vc = (v0 + alpha * best_disp).cpu().numpy()[inv].astype(np.float64)
            if np.max(np.abs(vc - v_np)) > 1e-6 and (xc := _exact_x(vc)) < best_x:
                best_x, v_new = xc, vc
                if alpha == 1.0:
                    break
    return replace(mesh, vertices=v_new, attributes={**mesh.attributes, "NORMAL": C.compute_vertex_normals_np(v_new.astype(np.float32), mesh.faces).astype(np.float64)})

def deform_contact_parts(base_mesh: Mesh, posed_parts: dict[str, Mesh], grounding: SceneGrounding, flex: float = DEFAULT_FLEX, side_axis: np.ndarray | None = None, device: str = "cuda") -> ContactDeformResult:
    flex_v, bv, p_keys = validate_flex(flex), base_mesh.vertices.astype(np.float32), list(posed_parts.keys())
    base_ext, base_bvh = float(np.linalg.norm(bv.max(0) - bv.min(0))), WarpMeshBVH(bv, base_mesh.faces.astype(np.int32), device=device)
    init_bvhs = {k: WarpMeshBVH(posed_parts[k].vertices.astype(np.float32), posed_parts[k].faces.astype(np.int32), device=device) for k in p_keys}
    pairs_before, tot_before = _audit_x(base_mesh, [posed_parts[k] for k in p_keys], base_bvh, [init_bvhs[k] for k in p_keys], device)
    def _bpid(k: str) -> str:
        return (k[:-2] + "_l") if (k.endswith("_r") and (k[:-2] + "_l") in grounding.parts) else (k[:-2] if (k.endswith("_r") and k[:-2] in grounding.parts) else k)
    soft_by_bp = {bp: is_soft_part(bp, grounding.parts[bp].sam_prompt if bp in grounding.parts else bp) for bp in grounding.part_order}
    rigid_over = {inner: {o for o, i in grounding.layer_edges if i == inner and o in soft_by_bp and not soft_by_bp[o]} for inner in grounding.part_order}
    ordered = [k for bp in _topological_order(list(grounding.part_order), grounding.layer_edges) for k in sorted(posed_parts) if _bpid(k) == bp]
    ordered.extend(k for k in sorted(posed_parts) if k not in ordered)
    bp_groups: dict[str, list[str]] = {}
    for k in ordered:
        bp_groups.setdefault(_bpid(k), []).append(k)
    side_u = C.unit(side_axis).astype(np.float32) if side_axis is not None else None
    mid_side, placed, deformed, def_bvhs, stats = (float(0.5 * ((bv @ side_u).min() + (bv @ side_u).max())) if side_u is not None else 0.0), [], {}, {}, {}
    for k in ordered:
        m, bp = posed_parts[k], _bpid(k)
        soft, mlo, mhi = soft_by_bp.get(bp, is_soft_part(bp)), m.vertices.min(0) - 0.06 * base_ext, m.vertices.max(0) + 0.06 * base_ext
        rel_in = [(pm, pb) for pbp, pm, pb, lo, hi in placed if pbp != bp and np.all((mhi >= lo) & (mlo <= hi))]
        out_r = [init_bvhs[ok] for ok in ordered if _bpid(ok) in rigid_over.get(bp, set())]
        s_clamp = (side_u, mid_side, 1.0 if float(np.dot(m.vertices.mean(0), side_u)) >= mid_side else -1.0) if (side_u is not None and len(bp_groups.get(bp, [])) >= 2) else None
        dm = _deform_one(m, init_bvhs[k], pairs_before[f"base<->{k}"], base_mesh, base_bvh, rel_in, out_r, soft, flex_v, base_ext, s_clamp, device)
        deformed[k], stats[k] = dm, {"soft": soft, "max_disp_rel": round(float(np.linalg.norm(dm.vertices - m.vertices, axis=1).max()) / max(base_ext, 1e-6), 5)}
        def_bvhs[k] = (db := WarpMeshBVH(dm.vertices.astype(np.float32), dm.faces.astype(np.int32), device=device))
        placed.append((bp, dm, db, dm.vertices.min(0), dm.vertices.max(0)))
    pairs_after, tot_after = _audit_x(base_mesh, [deformed[k] for k in p_keys], base_bvh, [def_bvhs[k] for k in p_keys], device)
    return ContactDeformResult(deformed, {"crossings_before": int(tot_before), "crossings_after": int(tot_after), "pairs_before": pairs_before, "pairs_after": pairs_after, "parts": stats})
