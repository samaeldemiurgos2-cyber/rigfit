"""Stage 2: Zero-SAM multi-view grounding via 3D part Lab palettes, bare-base subtraction & Potts-CRF."""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from dataclasses import field, make_dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, label

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline.calibrate import CalibratedConceptView

_SHIFTS = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3), (-3, 3), (3, -3), (3, 3))
_NBRS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
PartGrounding = make_dataclass("PartGrounding", ["name", "part_id", "sam_prompt", "instance_count", "layer_over", "boxes_raw",
                                                 ("instance_masks", dict, field(default_factory=dict)), ("union_masks", dict, field(default_factory=dict))])
SceneGrounding = make_dataclass("SceneGrounding", ["parts", "part_order", "label_maps", "layer_edges",
                                                   ("interlock_reversals", list, field(default_factory=list)), ("raw_gemini_json", dict, field(default_factory=dict))])

def _rsz(m: np.ndarray, size: int, is_bool: bool = True) -> np.ndarray:
    arr = m if m.shape == (size, size) else np.asarray(Image.fromarray((m.astype(np.uint8) * 255) if is_bool else m.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST))
    return (arr > 127 if arr.dtype != bool else arr) if is_bool else arr.astype(np.int32)
def _part_lab_palette(mesh: Mesh, k: int = 16) -> np.ndarray:
    rgb = C.bake_vertex_colors(mesh)
    lab = C.rgb_to_lab_np(rgb[::max(1, len(rgb) // 4096)])
    if len(lab) <= k:
        return lab
    c = [lab[int(np.argmax(np.linalg.norm(lab[:, 1:], axis=1)))]]
    d2 = np.sum((lab - c[0]) ** 2, axis=1)
    for _ in range(k - 1):
        c.append(lab[nxt := int(np.argmax(d2))])
        d2 = np.minimum(d2, np.sum((lab - lab[nxt]) ** 2, axis=1))
    cent = np.stack(c, 0).astype(np.float32)
    for _ in range(6):
        idx = np.argmin(((lab[:, None] - cent[None]) ** 2).sum(-1), axis=1)
        cent = np.stack([lab[idx == j].mean(0) if (idx == j).any() else cent[j] for j in range(k)], 0).astype(np.float32)
    return cent
def _detect_points_are_yx(raw: dict) -> bool:
    xy = yx = 0
    for pr in (raw.get("parts") or {}).values():
        for insts in (pr.get("views") or {}).values():
            for inst in insts:
                if (box := inst.get("box_2d")) and len(box) == 4:
                    y0, x0, y1, x1 = box
                    for a, b in (p for p in (inst.get("pos_points") or []) if len(p) == 2):
                        xy, yx = xy + int(x0 - 25 <= a <= x1 + 25 and y0 - 25 <= b <= y1 + 25), yx + int(y0 - 25 <= a <= y1 + 25 and x0 - 25 <= b <= x1 + 25)
    return yx > xy
def _call_gemini_rest(views: dict[str, CalibratedConceptView], part_names: list[str], model: str) -> dict:
    if not (api_key := os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise RuntimeError("No cached stage2_gemini_raw.json and GEMINI_API_KEY is unset")
    vnames, req_parts = [v for v in C.CARDINAL_VIEWS if v in views], []
    for vn in vnames:
        buf = io.BytesIO()
        Image.fromarray(views[vn].rgb).save(buf, format="PNG")
        req_parts.extend([{"text": f"View: {vn}"}, {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}}])
    p_list = "\n".join(f"- PART_{i+1}: {n}" for i, n in enumerate(part_names))
    req_parts.append({"text": f"Locate each part across ({', '.join(vnames)}):\n{p_list}\nReturn JSON with parts->PART_i->(sam_prompt, instance_count, layer_over, views->vn->[{{side, box_2d:[ymin,xmin,ymax,xmax], pos_points:[[x,y]], neg_points:[[x,y]]}}]) in 0..1000."})
    body = json.dumps({"contents": [{"parts": req_parts}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0}}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}", data=body, headers={"Content-Type": "application/json"}), timeout=120) as resp:
        return json.loads(json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"])
def _matte_view_zero_sam(view: CalibratedConceptView, part_order: list[str], inst_specs: dict[str, list[dict]], palettes: dict[str, np.ndarray],
                         layer_rank: dict[str, int], pts_yx: bool, device: str) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    H, W, fg = view.rgb.shape[0], view.rgb.shape[1], view.fg
    lab_img, base_lab = (torch.tensor(C.rgb_to_lab_np(a.astype(np.float32) / 255.0), device=device) for a in (view.rgb, view.base_rgb))
    base_alp, fg_t = torch.tensor(view.base_alpha, device=device), torch.tensor(fg, device=device)
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    w_base, w_pos, w_mesh = (torch.tensor(w, device=device) for w in ([0.45, 1.0, 1.0], [0.65, 1.0, 1.0], [0.35, 1.0, 1.0]))
    d_base = torch.full((H, W), 80.0, device=device)
    for dy, dx in _SHIFTS:
        d_base = torch.where(torch.roll(base_alp, (dy, dx), (0, 1)), torch.minimum(d_base, torch.linalg.norm((lab_img - torch.roll(base_lab, (dy, dx), (0, 1))) * w_base, dim=-1)), d_base)
    if not (vis_pids := [p for p in part_order if inst_specs.get(p)]):
        return np.zeros((H, W), dtype=np.int32), {p: [] for p in part_order}
    def _to_px(pt):
        py, px = (pt[0] * H / 1000, pt[1] * W / 1000) if pts_yx else (pt[1] * H / 1000, pt[0] * W / 1000)
        return py, px, int(np.clip(round(py), 0, H - 1)), int(np.clip(round(px), 0, W - 1))
    energies, p_boxes, p_pos = [torch.where(torch.tensor(binary_dilation(view.base_alpha, iterations=4), device=device), d_base / 14.5, torch.full((H, W), 28.0, device=device))], {}, {}
    for pid in vis_pids:
        e_p, bxs, ppts_all = torch.full((H, W), 50.0, device=device), [], []
        d_mesh = torch.linalg.norm((lab_img.unsqueeze(2) - torch.tensor(palettes[pid], device=device, dtype=torch.float32)[None, None]) * w_mesh, dim=-1).min(-1).values / 16.0
        for inst in inst_specs[pid]:
            y0, x0, y1, x1 = inst["box_2d"]
            py0, px0, py1, px1 = max(0, int(round(y0 * H / 1000))), max(0, int(round(x0 * W / 1000))), min(H, int(round(y1 * H / 1000))), min(W, int(round(x1 * W / 1000)))
            if py1 <= py0 + 2 or px1 <= px0 + 2:
                continue
            bxs.append((py0, px0, py1, px1))
            bh, bw = max(py1 - py0, 4), max(px1 - px0, 4)
            pad_y, pad_x = max(3, int(0.06 * bh)), max(3, int(0.06 * bw))
            in_t, in_p = (yy >= py0) & (yy <= py1) & (xx >= px0) & (xx <= px1), (yy >= py0 - pad_y) & (yy <= py1 + pad_y) & (xx >= px0 - pad_x) & (xx <= px1 + pad_x)
            p_cols, n_cols, pts_p, pts_n = [], [], [], []
            for pt in (inst.get("pos_points") or []):
                py, px, iy, ix = _to_px(pt)
                pts_p.append((py, px))
                ppts_all.append((py, px))
                if (pf := fg_t[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4]).any():
                    p_cols.extend([lab_img[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4][pf].mean(0), lab_img[iy, ix]])
            for pt in (inst.get("neg_points") or []):
                py, px, iy, ix = _to_px(pt)
                pts_n.append((py, px))
                if fg_t[iy, ix]:
                    n_cols.append(lab_img[iy, ix])
            e_col = 0.65 * torch.minimum(d_pos := torch.linalg.norm((lab_img.unsqueeze(2) - torch.stack(p_cols)[None, None]) * w_pos, dim=-1).min(-1).values / 15.0, d_mesh + 0.25) + 0.35 * d_pos if p_cols else d_mesh
            if n_cols:
                e_col = e_col + 0.60 * F.relu(0.75 - torch.linalg.norm((lab_img.unsqueeze(2) - torch.stack(n_cols)[None, None]) * w_pos, dim=-1).min(-1).values / 15.0)
            diag, cy, cx = float(np.hypot(bh, bw)), 0.5 * (py0 + py1), 0.5 * (px0 + px1)
            e_sp = torch.where(in_t, torch.zeros_like(e_col), torch.full_like(e_col, 0.95)) + 0.28 * (((yy - cy) / (0.6 * bh)) ** 2 + ((xx - cx) / (0.6 * bw)) ** 2).clamp(0, 3.0)
            for py, px in pts_p:
                e_sp = e_sp - 1.20 * torch.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2.0 * max(0.095 * diag, 5.5) ** 2))
            for py, px in pts_n:
                e_sp = e_sp + 2.50 * torch.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2.0 * max(0.08 * diag, 5.0) ** 2))
            e_p = torch.where(in_p, torch.minimum(e_p, e_col + e_sp - 0.22 * float(layer_rank.get(pid, 0))), e_p)
        p_boxes[pid], p_pos[pid] = bxs, ppts_all
        energies.append(e_p)

    E = torch.stack(energies, 0)
    Q = F.softmax(-E / 0.55, dim=0)
    ws = [torch.exp(-((lab_img - torch.roll(lab_img, (dy, dx), (0, 1))) ** 2).sum(-1) / 242.0) * (0.7 if dy and dx else 1.0) for dy, dx in _NBRS]
    for _ in range(10):
        Q = F.softmax((-E + 2.6 * sum(w.unsqueeze(0) * torch.roll(Q, (dy, dx), (1, 2)) for (dy, dx), w in zip(_NBRS, ws))) / 0.55, dim=0)
    win = Q.argmax(0).cpu().numpy()
    win[~fg] = 0
    pid_g, lmap, inst_out = {p: i + 1 for i, p in enumerate(part_order)}, np.zeros((H, W), dtype=np.int32), {p: [] for p in part_order}
    for k, pid in enumerate(vis_pids, 1):
        m = win == k
        if m.sum() < 25 and p_boxes[pid]:
            qk = Q[k].cpu().numpy()
            for py0, px0, py1, px1 in p_boxes[pid]:
                sub = np.zeros((H, W), dtype=bool)
                sub[py0:py1, px0:px1] = True
                m |= sub & fg & (qk >= max(0.18, 0.45 * float(qk[sub & fg].max()) if (sub & fg).any() else 0.5))
        cc, ncc = label(m)
        if ncc > 1:
            sz = np.bincount(cc.ravel())
            sz[0] = 0
            keep = set(np.where(sz >= max(24, int(0.12 * int(sz.max()))))[0].tolist()) | {int(cc[int(np.clip(round(py), 0, H - 1)), int(np.clip(round(px), 0, W - 1))]) for py, px in p_pos[pid]}
            m = np.isin(cc, [c for c in keep if c > 0])
        lmap[m] = pid_g[pid]
        if len(p_boxes[pid]) <= 1:
            inst_out[pid] = [m] if m.any() else []
        else:
            for py0, px0, py1, px1 in p_boxes[pid]:
                sub = np.zeros((H, W), dtype=bool)
                sub[max(0, py0 - 8):min(H, py1 + 8), max(0, px0 - 8):min(W, px1 + 8)] = True
                if (m & sub).any():
                    inst_out[pid].append(m & sub)
    return lmap, inst_out

def ground_parts_in_concepts(views: dict[str, CalibratedConceptView], part_meshes: dict[str, Mesh], cache_dir: Path | None = None,
                             gemini_model: str = "gemini-2.5-flash", device: str = "cuda") -> SceneGrounding:
    part_order, vnames = sorted(part_meshes.keys()), [v for v in C.CARDINAL_VIEWS if v in views]
    sz = views[vnames[0]].rgb.shape[0]
    gp, mp, rp = ((cache_dir / f) if cache_dir else None for f in ("stage2_grounding.json", "stage2_masks.npz", "stage2_gemini_raw.json"))
    if gp and mp and gp.exists() and mp.exists() and (meta := json.loads(gp.read_text(encoding="utf-8"))).get("part_order") == part_order:
        npz = np.load(mp)
        lmaps, parts_out = {vn: _rsz(npz[f"label__{vn}"], sz, False) for vn in vnames if f"label__{vn}" in npz}, {}
        for pid in part_order:
            pd = meta["parts"][pid]
            im = {vn: [_rsz(npz[f"inst__{pid}__{vn}__{i}"], sz) for i in range(16) if f"inst__{pid}__{vn}__{i}" in npz] for vn in vnames}
            um = {vn: (_rsz(npz[f"union__{pid}__{vn}"], sz) if f"union__{pid}__{vn}" in npz else (np.logical_or.reduce(im[vn]) if im[vn] else np.zeros((sz, sz), bool))) for vn in vnames}
            parts_out[pid] = PartGrounding(pid, pd["part_id"], pd.get("sam_prompt", pid), int(pd.get("instance_count", 1)), list(pd.get("layer_over", [])), pd.get("boxes_raw", {}), im, um)
        return SceneGrounding(parts_out, part_order, lmaps, [(a, b) for a, b in meta.get("layer_edges", [])], raw_gemini_json=meta.get("raw_gemini_json", {}))
    raw = json.loads(rp.read_text(encoding="utf-8")) if (rp and rp.exists()) else _call_gemini_rest(views, part_order, gemini_model)
    if rp and not rp.exists():
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    t2n, raw_p, pts_yx = {f"PART_{i+1}": p for i, p in enumerate(part_order)}, raw.get("parts") or {}, _detect_points_are_yx(raw)
    palettes, edges, pmeta = {pid: _part_lab_palette(part_meshes[pid]) for pid in part_order}, [], {}
    for i, pid in enumerate(part_order):
        pr = raw_p.get(tag := f"PART_{i+1}") or raw_p.get(pid) or {}
        over = [t2n[t] for t in (pr.get("layer_over") or []) if t in t2n and t2n[t] != pid]
        edges.extend((pid, b) for b in over)
        pmeta[pid] = {"part_id": tag, "sam_prompt": pr.get("sam_prompt", pid), "instance_count": int(pr.get("instance_count", 1)), "layer_over": over, "boxes_raw": pr.get("views") or {}}
    rank = {p: 0 for p in part_order}
    for _ in range(len(part_order)):
        for a, b in edges:
            rank[a] = max(rank[a], rank[b] + 1)
    lmaps, all_inst = {}, {p: {} for p in part_order}
    for vn in vnames:
        lmaps[vn], ims = _matte_view_zero_sam(views[vn], part_order, {p: (pmeta[p]["boxes_raw"].get(vn) or []) for p in part_order}, palettes, rank, pts_yx, device)
        for p in part_order:
            all_inst[p][vn] = ims[p]
    parts_out = {p: PartGrounding(p, pmeta[p]["part_id"], pmeta[p]["sam_prompt"], pmeta[p]["instance_count"], pmeta[p]["layer_over"], pmeta[p]["boxes_raw"], all_inst[p],
                                  {vn: (np.logical_or.reduce(all_inst[p][vn]) if all_inst[p][vn] else np.zeros((sz, sz), bool)) for vn in vnames}) for p in part_order}
    if gp and mp:
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text(json.dumps({"schema_version": 5, "part_order": part_order, "layer_edges": [list(e) for e in edges], "interlock_reversals": [], "raw_gemini_json": raw, "parts": pmeta}, indent=2), encoding="utf-8")
        arrs = {f"label__{vn}": lmaps[vn].astype(np.uint8) for vn in vnames}
        for p in part_order:
            for vn in vnames:
                arrs[f"union__{p}__{vn}"] = parts_out[p].union_masks[vn]
                arrs.update({f"inst__{p}__{vn}__{idx}": m for idx, m in enumerate(parts_out[p].instance_masks[vn])})
        np.savez_compressed(mp, **arrs)
    return SceneGrounding(parts_out, part_order, lmaps, edges, raw_gemini_json=raw)
