"""Stage 2: which part every pixel of the pictures shows. A VLM boxes the parts and says which lies over which; SAM (segment.py) turns the boxes into masks."""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from dataclasses import field, make_dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline import segment as S
from rigfit.pipeline.calibrate import CalibratedConceptView, square

PartGrounding = make_dataclass("PartGrounding", ["name", "part_id", "sam_prompt", "instance_count", "layer_over", "boxes_raw",
                                                 ("instance_masks", dict, field(default_factory=dict)), ("union_masks", dict, field(default_factory=dict))])
SceneGrounding = make_dataclass("SceneGrounding", ["parts", "part_order", "label_maps", "layer_edges",
                                                   ("interlock_reversals", list, field(default_factory=list)), ("raw_gemini_json", dict, field(default_factory=dict))])

def _rsz(m: np.ndarray, size: int, is_bool: bool = True) -> np.ndarray:
    arr = m if m.shape == (size, size) else np.asarray(Image.fromarray((m.astype(np.uint8) * 255) if is_bool else m.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST))
    return (arr > 127 if arr.dtype != bool else arr) if is_bool else arr.astype(np.int32)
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
def _regions(raw_p: dict, vnames: list[str], pts_yx: bool) -> list[tuple[int, S.Region]]:
    """Every place the VLM found a part in: the part's number, and what to ask for its mask."""
    def point(p: list[float]) -> tuple[float, float]:
        return (p[1] / 1000, p[0] / 1000) if pts_yx else (p[0] / 1000, p[1] / 1000)
    out = []
    for i, pr in raw_p.items():
        for vn in vnames:
            for inst in (pr.get("views") or {}).get(vn) or []:
                y0, x0, y1, x1 = (min(max(c / 1000, 0.0), 1.0) for c in inst["box_2d"])
                if x1 > x0 and y1 > y0:
                    out.append((i, S.Region(vn, pr["sam_prompt"], (x0, y0, x1, y1), tuple(point(p) for p in inst.get("pos_points") or []), tuple(point(p) for p in inst.get("neg_points") or []))))
    return out
def ground_parts_in_concepts(views: dict[str, CalibratedConceptView], concepts: dict[str, np.ndarray], part_meshes: dict[str, Mesh], cache_dir: Path | None = None,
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
    edges, pmeta = [], {}
    for i, pid in enumerate(part_order):
        pr = raw_p.get(tag := f"PART_{i+1}") or raw_p.get(pid) or {}
        over = [t2n[t] for t in (pr.get("layer_over") or []) if t in t2n and t2n[t] != pid]
        edges.extend((pid, b) for b in over)
        pmeta[pid] = {"part_id": tag, "sam_prompt": pr.get("sam_prompt", pid), "instance_count": int(pr.get("instance_count", 1)), "layer_over": over, "boxes_raw": pr.get("views") or {}}
    regions = _regions({i: {**pmeta[p], "views": pmeta[p]["boxes_raw"]} for i, p in enumerate(part_order, 1)}, vnames, pts_yx)
    masks, masks_by = S.segment({vn: square(concepts[vn]) for vn in vnames}, [r for _, r in regions], device)
    lmaps, all_inst = {vn: np.zeros((sz, sz), np.int32) for vn in vnames}, {p: {vn: [] for vn in vnames} for p in part_order}
    for (i, r), m in sorted(zip(regions, masks), key=lambda found: -found[1].mean()):  # a small mask inside a large one lies on it
        m = (np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((sz, sz), Image.Resampling.BOX)) > 127) & views[r.view].fg
        lmaps[r.view][m] = i
        all_inst[part_order[i - 1]][r.view].append(m)
    parts_out = {p: PartGrounding(p, pmeta[p]["part_id"], pmeta[p]["sam_prompt"], pmeta[p]["instance_count"], pmeta[p]["layer_over"], pmeta[p]["boxes_raw"], all_inst[p],
                                  {vn: (np.logical_or.reduce(all_inst[p][vn]) if all_inst[p][vn] else np.zeros((sz, sz), bool)) for vn in vnames}) for p in part_order}
    if gp and mp:
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text(json.dumps({"schema_version": 5, "masks_by": masks_by, "part_order": part_order, "layer_edges": [list(e) for e in edges], "interlock_reversals": [], "raw_gemini_json": raw, "parts": pmeta}, indent=2), encoding="utf-8")
        arrs = {f"label__{vn}": lmaps[vn].astype(np.uint8) for vn in vnames}
        for p in part_order:
            for vn in vnames:
                arrs[f"union__{p}__{vn}"] = parts_out[p].union_masks[vn]
                arrs.update({f"inst__{p}__{vn}__{idx}": m for idx, m in enumerate(parts_out[p].instance_masks[vn])})
        np.savez_compressed(mp, **arrs)
    return SceneGrounding(parts_out, part_order, lmaps, edges, raw_gemini_json=raw)
