"""Stage 2: which part every pixel of the pictures shows. A VLM boxes the parts and says which lies over which; SAM (segment.py) turns the boxes into masks. Or, without a VLM, match.py."""
from __future__ import annotations

import base64
import io
import json
import os
import warnings
from dataclasses import field, make_dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from rigfit.core.types import Mesh
from rigfit.pipeline import common as C
from rigfit.pipeline import segment as S
from rigfit.pipeline.calibrate import CalibratedConceptView, square
from rigfit.pipeline.match import is_pair, label_pictures, settle
from rigfit.pipeline.segment import post_json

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
GEMINI = "gemini-3.8-flash"  # nearly the best of those tried, and the cheapest: docs/quickstart.md
# whose keys Gemini can be asked with, the first one set is used: Google's own, or those of services that pass the question on
GOOGLE, RESOLD = "https://generativelanguage.googleapis.com/v1beta/models", {"OPENROUTER_API_KEY": "https://openrouter.ai/api/v1", "AI_GATEWAY_API_KEY": "https://ai-gateway.vercel.sh/v1"}
def _gemini_key() -> str | None:
    """The name of the environment variable that holds the key."""
    return next((name for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", *RESOLD) if os.environ.get(name)), None)
def _answer_schema(tags: list[str], vnames: list[str]) -> dict:
    """The form of the answer that _ASK describes, as a JSON schema: left to themselves models drop a bracket now and then."""
    def obj(of: dict) -> dict:
        return {"type": "object", "properties": of, "required": list(of), "additionalProperties": False}
    def many(of: dict) -> dict:
        return {"type": "array", "items": of}
    whole, text = {"type": "integer"}, {"type": "string"}
    found = obj({"box_2d": many(whole), "pos_points": many(many(whole)), "neg_points": many(many(whole))})
    part = obj({"sam_prompt": text, "instance_count": whole, "layer_over": many(text), "views": obj({vn: many(found) for vn in vnames})})
    return obj({"parts": obj({tag: part for tag in tags})})
def _ask_gemini(model: str, said: list[str | np.ndarray], schema: dict) -> dict:
    """The JSON, of the form given, that the model answers to texts and pictures."""
    if not (name := _gemini_key()):
        raise RuntimeError(f"{model} was asked for, but none of GEMINI_API_KEY, {', '.join(RESOLD)} is set")
    def png(picture: np.ndarray) -> str:
        Image.fromarray(picture).save(buf := io.BytesIO(), format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    if name in RESOLD:
        content = [{"type": "text", "text": s} if isinstance(s, str) else {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png(s)}"}} for s in said]
        answer = post_json(f"{RESOLD[name]}/chat/completions", {"Authorization": f"Bearer {os.environ[name]}"},
                           {"model": f"google/{model}", "messages": [{"role": "user", "content": content}], "response_format": {"type": "json_schema", "json_schema": {"name": "parts", "strict": True, "schema": schema}}, "temperature": 0.0}, f"{model} ({name})")
        return json.loads(answer["choices"][0]["message"]["content"])
    answer = post_json(f"{GOOGLE}/{model}:generateContent", {"x-goog-api-key": os.environ[name]},
                       {"contents": [{"parts": [{"text": s} if isinstance(s, str) else {"inline_data": {"mime_type": "image/png", "data": png(s)}} for s in said]}], "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema, "temperature": 0.0}}, f"{model} ({name})")
    return json.loads("".join(p.get("text", "") for p in answer["candidates"][0]["content"]["parts"]))
def _as_lists(raw: dict) -> dict:
    """The answer with a list of instances for every view: some models leave the list out around a single one, or say null for none."""
    for part in raw["parts"].values():
        part["views"] = {vn: found if isinstance(found, list) else [found] if found else [] for vn, found in (part.get("views") or {}).items()}
    return raw
_ASK = """Find every part in the pictures of the subject. Answer with JSON: {"parts": {"PART_1": {...}, ...}}, for each part
- "sam_prompt": a few words that describe this part and nothing else, by its colour, material and form as the subject's pictures show it
- "instance_count": 2 if the model is one of a left and right pair (one boot) and the subject wears or has both, otherwise 1
- "layer_over": the parts (as "PART_2") that this one lies on top of
- "views": for each of VIEWS a list with one entry for every instance that can be seen, empty if none can:
  "box_2d": [ymin, xmin, ymax, xmax] tightly around everything that can be seen of it,
  "pos_points": three points [y, x] on it, "neg_points": two points [y, x] close to it but not on it
All coordinates are from 0 to 1000 in the picture they are for."""
def _part_picture(part: C.GpuMesh, ren: C.NvDiffRenderer, size: int = 320) -> np.ndarray:
    """The part as given, from four sides, next to one another."""
    v = part.verts_full.detach().cpu().numpy()
    lo, hi = v.min(0), v.max(0)
    cams = []
    for eye in ((0.0, -1.0, 0.0), (0.65, -0.7, 0.3), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        ray = -C.unit(np.array(eye))
        right = C.unit(np.cross(ray, [0.0, 0.0, 1.0]))
        cams.append(C.OrthoCamera("part", right, np.cross(right, ray), ray, 0.5 * (lo + hi), size / float(np.linalg.norm(hi - lo)), size))
    shown = ren.render_views_vcol(part.verts_full, part.faces_full, part.vcol_full, part.norms_full, cams, resolution=size, shade=True, antialias=True, bg_color=0.94)[0]
    return np.concatenate((shown.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), 1)
def _call_gemini(views: dict[str, CalibratedConceptView], concepts: dict[str, np.ndarray], parts: list[C.GpuMesh], ren: C.NvDiffRenderer, model: str) -> dict:
    """Where the pictures show each part, what it looks like there, and what it lies over: asked with pictures of the parts and of the bare base, not with their names."""
    vnames, said = [v for v in C.CARDINAL_VIEWS if v in views], []
    for vn in vnames:
        said += [f"The complete subject, {vn}:", square(concepts[vn])]
    for vn in vnames:
        said += [f"Its bare base, {vn}; what the base already has is not a part:", views[vn].base_rgb]
    for i, part in enumerate(parts, 1):
        said += [f"The loose part PART_{i} from four sides, not placed or turned as on the subject:", _part_picture(part, ren)]
    return _as_lists(_ask_gemini(model, [*said, _ASK.replace("VIEWS", ", ".join(vnames))], _answer_schema([f"PART_{i}" for i in range(1, len(parts) + 1)], vnames)))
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
def ground_parts_in_concepts(views: dict[str, CalibratedConceptView], concepts: dict[str, np.ndarray], part_meshes: dict[str, Mesh], part_gpus: dict[str, C.GpuMesh], base_gpu: C.GpuMesh, ren: C.NvDiffRenderer,
                             cache_dir: Path | None = None, gemini_model: str | None = None, device: str = "cuda") -> SceneGrounding:
    """Which pixels show which part: what the cache directory has of it, and the rest found out. ``gemini_model`` says where the parts are;
    "none": nobody does, they are found by what they look like (match.py); None: GEMINI if there is a key for it, else "none"."""
    part_order, vnames = sorted(part_meshes.keys()), [v for v in C.CARDINAL_VIEWS if v in views]
    sz = views[vnames[0]].rgb.shape[0]
    gp, mp, rp = ((cache_dir / f) if cache_dir else None for f in ("stage2_grounding.json", "stage2_masks.npz", "stage2_gemini_raw.json"))
    if gp and mp and gp.exists() and mp.exists() and (meta := json.loads(gp.read_text(encoding="utf-8"))).get("part_order") == part_order and gemini_model in (None, meta.get("gemini_model")):
        npz = np.load(mp)
        lmaps, parts_out = {vn: _rsz(npz[f"label__{vn}"], sz, False) for vn in vnames if f"label__{vn}" in npz}, {}
        for pid in part_order:
            pd = meta["parts"][pid]
            im = {vn: [_rsz(npz[f"inst__{pid}__{vn}__{i}"], sz) for i in range(16) if f"inst__{pid}__{vn}__{i}" in npz] for vn in vnames}
            um = {vn: (_rsz(npz[f"union__{pid}__{vn}"], sz) if f"union__{pid}__{vn}" in npz else (np.logical_or.reduce(im[vn]) if im[vn] else np.zeros((sz, sz), bool))) for vn in vnames}
            parts_out[pid] = PartGrounding(pid, pd["part_id"], pd.get("sam_prompt", pid), int(pd.get("instance_count", 1)), list(pd.get("layer_over", [])), pd.get("boxes_raw", {}), im, um)
        return SceneGrounding(parts_out, part_order, lmaps, [(a, b) for a, b in meta.get("layer_edges", [])], raw_gemini_json=meta.get("raw_gemini_json", {}))
    raw = _as_lists(json.loads(rp.read_text(encoding="utf-8"))) if rp and rp.exists() else {}
    raw = raw if gemini_model in (None, raw.get("model")) else {}  # what another model said is not what was asked for
    asked = raw.get("model") or gemini_model or (GEMINI if raw or _gemini_key() else "none")
    sees, edges, pmeta = {vn: square(concepts[vn]) for vn in vnames}, [], {}
    lmaps, all_inst = {vn: np.zeros((sz, sz), np.int32) for vn in vnames}, {p: {vn: [] for vn in vnames} for p in part_order}
    if asked == "none":
        if gemini_model is None:
            warnings.warn("no key for Gemini (GEMINI_API_KEY) is set: the parts are found without Gemini, which is clearly worse (docs/quickstart.md)", stacklevel=2)
        masks_by = "SAM 2.1 and DINOv2, without a VLM"
        lmaps = label_pictures({vn: views[vn] for vn in vnames}, sees, base_gpu, [part_gpus[p] for p in part_order], ren, device)
        middle = 0.5 * (base_gpu.verts_full.amin(0) + base_gpu.verts_full.amax(0)).cpu().numpy()
        for i, pid in enumerate(part_order, 1):
            all_inst[pid] = {vn: [m] if (m := lmaps[vn] == i).any() else [] for vn in vnames}
            pair = is_pair([(lmaps[vn] == i, views[vn].cam.world_to_px(middle[None])[0, 0]) for vn in ("front", "back") if vn in vnames])
            pmeta[pid] = {"part_id": f"PART_{i}", "sam_prompt": pid, "instance_count": 1 + pair, "layer_over": [], "boxes_raw": {}}
    else:
        if not raw:
            raw = {"model": asked, **_call_gemini(views, concepts, [part_gpus[p] for p in part_order], ren, asked)}
            if rp:
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        t2n, raw_p, pts_yx = {f"PART_{i+1}": p for i, p in enumerate(part_order)}, raw.get("parts") or {}, _detect_points_are_yx(raw)
        for i, pid in enumerate(part_order):
            pr = raw_p.get(tag := f"PART_{i+1}") or raw_p.get(pid) or {}
            over = [t2n[t] for t in (pr.get("layer_over") or []) if t in t2n and t2n[t] != pid]
            edges.extend((pid, b) for b in over)
            pmeta[pid] = {"part_id": tag, "sam_prompt": pr.get("sam_prompt", pid), "instance_count": int(pr.get("instance_count", 1)), "layer_over": over, "boxes_raw": pr.get("views") or {}}
        regions = _regions({i: {**pmeta[p], "views": pmeta[p]["boxes_raw"]} for i, p in enumerate(part_order, 1)}, vnames, pts_yx)
        masks, masks_by = S.segment(sees, [r for _, r in regions], device)
        for (i, r), m in zip(regions, masks):
            m = (np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((sz, sz), Image.Resampling.BOX)) > 127) & views[r.view].fg
            lmaps[r.view][m] = i
            all_inst[part_order[i - 1]][r.view].append(m)
        claims = {vn: np.stack([np.logical_or.reduce([np.zeros((sz, sz), bool), *all_inst[p][vn]]) for p in part_order]) for vn in vnames}
        for vn, (several, labels) in settle({vn: views[vn] for vn in vnames}, sees, claims, [part_gpus[p] for p in part_order], ren, device).items():
            lmaps[vn][several] = labels
    parts_out = {p: PartGrounding(p, pmeta[p]["part_id"], pmeta[p]["sam_prompt"], pmeta[p]["instance_count"], pmeta[p]["layer_over"], pmeta[p]["boxes_raw"], all_inst[p],
                                  {vn: (np.logical_or.reduce(all_inst[p][vn]) if all_inst[p][vn] else np.zeros((sz, sz), bool)) for vn in vnames}) for p in part_order}
    if gp and mp:
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text(json.dumps({"schema_version": 5, "gemini_model": asked, "masks_by": masks_by, "part_order": part_order, "layer_edges": [list(e) for e in edges], "interlock_reversals": [], "raw_gemini_json": raw, "parts": pmeta}, indent=2), encoding="utf-8")
        arrs = {f"label__{vn}": lmaps[vn].astype(np.uint8) for vn in vnames}
        for p in part_order:
            for vn in vnames:
                arrs[f"union__{p}__{vn}"] = parts_out[p].union_masks[vn]
                arrs.update({f"inst__{p}__{vn}__{idx}": m for idx, m in enumerate(parts_out[p].instance_masks[vn])})
        np.savez_compressed(mp, **arrs)
    return SceneGrounding(parts_out, part_order, lmaps, edges, raw_gemini_json=raw)
