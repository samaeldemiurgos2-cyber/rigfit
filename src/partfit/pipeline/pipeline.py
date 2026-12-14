"""The whole assembly, from a scene's directory to its exported models and report."""
from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from partfit.config import WARPS, save_config
from partfit.core.types import Mesh
from partfit.pipeline import common as C
from partfit.pipeline import export as E
from partfit.pipeline.calibrate import calibrate_base_to_concepts, square
from partfit.pipeline.deform import deform_contact_parts
from partfit.pipeline.freedom import affine as affine_setting
from partfit.pipeline.freedom import deform as deform_setting
from partfit.pipeline.freedom import per_part
from partfit.pipeline.grounding import ground_parts_in_concepts
from partfit.pipeline.match import label_pictures
from partfit.pipeline.reshape import aim_views, reshape_parts, stack_parts
from partfit.pipeline.solve_pose import solve_stages3_4
from partfit.pipeline.warp import needed, stretch_asset, stretch_pictures


def layers(stacked: dict) -> list[tuple[str, str]]:
    """(outer, inner) for every two parts the pictures show over one another: the one more often on top first."""
    over = stacked["shown_over"]
    return [(a, b) for a in over for b, n in over[a].items() if n > over.get(b, {}).get(a, 0)]


def preview(path: Path, views: dict, base: Mesh, parts: list[Mesh], ren: C.NvDiffRenderer, device: str) -> None:
    """The pictures, and under each the result seen the same way."""
    gpu = [C.build_gpu_mesh(m, m.name, center=False, device=device) for m in (base, *parts)]
    light = torch.tensor([0.35, -0.5, 0.79], device=device)  # from above, a little from the front and the side
    shaded = [g.vcol_full * (0.6 + 0.4 * (g.norms_full @ light).abs())[:, None] for g in gpu]
    colour, alpha, _ = ren.render_joint_scene([g.verts_full for g in gpu], [g.faces_full for g in gpu], shaded, [v.cam for v in views.values()], resolution=next(iter(views.values())).cam.img_size)
    below = ((colour + 1 - alpha).clamp(0, 1) * 255).byte().cpu().numpy()
    Image.fromarray(np.vstack([np.hstack([v.rgb for v in views.values()]), np.hstack(below)])).save(path)


def assemble_scene(scene_dir: str | Path, out_dir: str | Path, *, ren: C.NvDiffRenderer | None = None, device: str = "cuda",
                   output_mode: str = "assembled", part_frame: str = "local", affine: bool | Mapping[str, bool] = True, deform: float | Mapping[str, float] = 1.0,
                   img_size: int = 512, gemini_model: str | None = None, cache_dir: str | Path | None = None, contact: bool = False, warp: str = "model") -> dict:
    """Put the parts of a scene onto its base as its pictures show them, and export the result.

    The cameras are aimed at the base by the pictures' label maps (Stage 2b). The posed parts are reshaped
    to the pictures (Stage 4b: every part moves, turns and grows, and its shape changes as far as it may)
    and their layers are put in the order the pictures show (Stage 5b). ``contact`` also runs the
    crossing-gated contact stage (Stage 5) in between. ``affine`` says whether a part's proportions
    may change, ``deform`` how freely it deforms beyond that (0: never, 1: the default, up to 4). Each is one
    value for all parts, or a mapping from part names (file stems in ``parts_raw``). With both at 0 a part
    is only moved, turned and sized as a whole. Where the pictures show the base with other proportions than
    it has, ``warp`` says what gives way: the base ``model`` (the default), the ``image``, or ``none``. ``gemini_model`` is
    asked where the pictures show the parts: None is the default model if there is a key for it, "none" does without.
    """
    if warp not in WARPS:
        raise ValueError(f"warp must be one of {WARPS}, got {warp!r}")
    if output_mode not in E.VALID_OUTPUT_MODES or part_frame not in E.VALID_PART_FRAMES:
        raise ValueError(f"Invalid output_mode={output_mode!r} or part_frame={part_frame!r}")
    t_total, pdir, odir = time.perf_counter(), Path(scene_dir), Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    base_raw, base_asset, parts_raw, concepts, up_v, fwd_v = C.load_pair_scene(pdir)
    affine, deform = per_part(parts_raw, affine_setting, affine), per_part(parts_raw, deform_setting, deform)
    stiff = {pid for pid, x in deform.items() if x == 0}
    norm, ren = C.compute_scene_normalization(base_raw), ren or C.NvDiffRenderer(device=device)
    base_norm = norm.normalize_mesh(base_raw, recenter_scene=True)
    base_gpu = C.build_gpu_mesh(base_norm, "base", center=False, proxy_faces=12000, device=device)
    part_gpus = {k: C.build_gpu_mesh(m, k, center=True, proxy_faces=8000, device=device) for k, m in parts_raw.items()}
    t0 = time.perf_counter()
    views = calibrate_base_to_concepts(base_gpu, concepts, up_v, fwd_v, ren, img_size=img_size, device=device)
    t_s1, t0 = time.perf_counter() - t0, time.perf_counter()
    grounding = ground_parts_in_concepts(views, concepts, parts_raw, part_gpus, base_gpu, ren, cache_dir=Path(cache_dir) if cache_dir is not None else (odir / "cache"), gemini_model=gemini_model, device=device)
    t_s2, t0 = time.perf_counter() - t0, time.perf_counter()
    views, aimed = aim_views(base_gpu, views, grounding, ren, device=device)
    axes, changed = np.stack([C.unit(np.cross(up_v, fwd_v)), C.unit(up_v), C.unit(fwd_v)], 1), None
    if warp != "none":
        cam = next(iter(views.values())).cam
        stretch = aim_views(base_gpu, views, grounding, ren, device=device, axes=axes)[1]["stretch"]
        if needed(stretch, base_norm.vertices, axes, cam.px_per_m, cam.img_size):
            changed = [round(x, 4) for x in stretch]
            if warp == "model":
                base_asset = stretch_asset(base_asset, stretch, axes)
                base_raw = C.one_mesh(base_asset, "base")
                base_norm = norm.normalize_mesh(base_raw)
                base_gpu = C.build_gpu_mesh(base_norm, "base", center=False, proxy_faces=12000, device=device)
            else:
                views, grounding = stretch_pictures(views, grounding, stretch, axes)
            views, aimed = aim_views(base_gpu, views, grounding, ren, device=device)
    t_s2b, t0 = time.perf_counter() - t0, time.perf_counter()
    poses, posed_norm = solve_stages3_4(base_norm, parts_raw, part_gpus, views, grounding, up_v, fwd_v, ren, affine, device=device)
    if grounding.by_looks:  # now that the parts have places, what looked like one of them far from it can be told apart, and the parts solved again
        placed = reshape_parts(base_norm, base_gpu, posed_norm, views, grounding, ren.ctx, affine, deform, device=device)[0]
        pictures = {vn: v.rgb if changed and warp == "image" else square(concepts[vn]) for vn, v in views.items()}
        labels = label_pictures(views, pictures, base_gpu, [part_gpus[p] for p in grounding.part_order], ren, device, [base_norm, *(placed[p] for p in grounding.part_order)])
        parts = {p: replace(grounding.parts[p], masks={vn: m == i for vn, m in labels.items()}) for i, p in enumerate(grounding.part_order, 1)}
        grounding = replace(grounding, parts=parts, label_maps=labels)
        poses, posed_norm = solve_stages3_4(base_norm, parts_raw, part_gpus, views, grounding, up_v, fwd_v, ren, affine, device=device)
    t_s34, t0 = time.perf_counter() - t0, time.perf_counter()
    posed_norm, reshaped = reshape_parts(base_norm, base_gpu, posed_norm, views, grounding, ren.ctx, affine, deform, device=device)
    t_s4b, t0, stage5 = time.perf_counter() - t0, time.perf_counter(), {}
    if contact:
        def_res = deform_contact_parts(base_norm, posed_norm, layers(stack_parts(base_norm, posed_norm, views, grounding, ren.ctx, device=device)[1]), deform, device=device)
        posed_norm, stage5 = def_res.deformed_parts, def_res.report
    posed_norm, stacked = stack_parts(base_norm, posed_norm, views, grounding, ren.ctx, rigid=stiff, device=device)
    t_s5 = time.perf_counter() - t0
    final_parts, glb_path = [norm.denormalize_mesh(posed_norm[k]) for k in sorted(posed_norm)], odir / f"{pdir.name}_assembled.glb"
    preview(odir / "stage5_final.png", views, base_norm, list(posed_norm.values()), ren, device)
    if output_mode in ("assembled", "both"):
        E.export_assembled_glb(base_raw, final_parts, glb_path, skeleton=base_asset.skeleton, animations=base_asset.animations)
    info = {pid: E.PartExportInfo(kinematic_class="rigid" if pid in stiff else "deformable", deformed=pid not in stiff, rotation_solver=poses[pid].rotation) for pid in parts_raw}
    sep = (E.export_separated_parts(base_raw, final_parts, odir, scene_name=pdir.name, part_frame=part_frame, skeleton=base_asset.skeleton, animations=base_asset.animations,
                                    base_source_path=None if changed and warp == "model" else pdir / "base.glb", base_asset=base_asset, part_info=info, layer_edges=layers(stacked))
           if output_mode in ("parts", "both") else None)
    report = {"pair": pdir.name, "glb": str(glb_path) if output_mode != "parts" else None, "output_mode": output_mode, "part_frame": part_frame if sep else None, "preview": str(odir / "stage5_final.png"),
              "assembly_manifest": str(sep["manifest_path"]) if sep else None, "parts_dir": str(sep["parts_dir"]) if sep else None, "part_files": {k: str(v) for k, v in sep["part_files"].items()} if sep else None,
              "affine": affine, "deform": deform, "warp": warp, "base_stretch": changed, "stage1_s": round(t_s1, 3), "stage2_s": round(t_s2, 3),
              "stage2b_s": round(t_s2b, 3), "stage3_4_s": round(t_s34, 3), "stage4b_s": round(t_s4b, 3), "stage5_s": round(t_s5, 3), "total_s": round(time.perf_counter() - t_total, 3),
              "stage2b": aimed, "stage4b": reshaped, "stage5": stage5, "stage5b": stacked, "crossings_before": stage5.get("crossings_before", -1), "crossings_after": stage5.get("crossings_after", -1),
              "parts": {k: {"scale": p.scale.tolist(), "translation": p.translation.tolist()} for k, p in poses.items()}}
    save_config(odir / "config.yaml", {"warp": warp, "contact": contact, "gemini_model": gemini_model, "output_mode": output_mode, "part_frame": part_frame}, {p: {"affine": affine[p], "deform": deform[p]} for p in affine})
    (odir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
