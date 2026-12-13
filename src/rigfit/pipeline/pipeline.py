"""End-to-end Nuclear Minimalist RigFit 5-stage assembly orchestrator."""
from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from rigfit.pipeline import common as C
from rigfit.pipeline import export as E
from rigfit.pipeline.calibrate import calibrate_base_to_concepts
from rigfit.pipeline.deform import deform_contact_parts
from rigfit.pipeline.freedom import affine as affine_setting
from rigfit.pipeline.freedom import deform as deform_setting
from rigfit.pipeline.freedom import per_part
from rigfit.pipeline.grounding import ground_parts_in_concepts
from rigfit.pipeline.reshape import aim_views, reshape_parts, stack_parts
from rigfit.pipeline.solve_pose import solve_stages3_4, twin_name


def assemble_scene(scene_dir: str | Path, out_dir: str | Path, *, ren: C.NvDiffRenderer | None = None, device: str = "cuda",
                   output_mode: str = "assembled", part_frame: str = "local", affine: bool | Mapping[str, bool] = True, deform: float | Mapping[str, float] = 1.0,
                   img_size: int = 512, gemini_model: str = "gemini-2.5-flash", cache_dir: str | Path | None = None, contact: bool = False, **_: object) -> dict:
    """Run the Nuclear Minimalist RigFit assembly pipeline.

    The cameras are aimed at the base by the pictures' label maps (Stage 2b). The posed parts are reshaped
    to the pictures (Stage 4b: every part moves, turns and grows, and its shape changes as far as it may)
    and their layers are put in the order the pictures show (Stage 5b). ``contact`` also runs the
    crossing-gated contact stage (Stage 5) in between. ``affine`` says whether a part's proportions
    may change, ``deform`` how freely it deforms beyond that (0: never, 1: the default, up to 4). Each is one
    value for all parts, or a mapping from part names (file stems in ``parts_raw``). With both at 0 a part
    is only moved, turned and sized as a whole.
    """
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
    grounding = ground_parts_in_concepts(views, parts_raw, cache_dir=Path(cache_dir) if cache_dir is not None else (odir / "cache"), gemini_model=gemini_model, device=device)
    t_s2, t0 = time.perf_counter() - t0, time.perf_counter()
    views, aimed = aim_views(base_gpu, views, grounding, ren, device=device)
    t_s2b, t0 = time.perf_counter() - t0, time.perf_counter()
    poses, posed_norm = solve_stages3_4(base_norm, parts_raw, part_gpus, views, grounding, up_v, fwd_v, ren, affine, device=device)
    t_s34, t0, side_u = time.perf_counter() - t0, time.perf_counter(), C.unit(np.cross(up_v, fwd_v))
    posed_norm, reshaped = reshape_parts(base_norm, base_gpu, posed_norm, poses, views, grounding, side_u.astype(np.float32), ren.ctx, affine, deform, device=device)
    t_s4b, t0, stage5 = time.perf_counter() - t0, time.perf_counter(), {}
    if contact:
        def_res = deform_contact_parts(base_norm, posed_norm, grounding, deform, side_axis=side_u, device=device)
        posed_norm, stage5 = def_res.deformed_parts, def_res.report
    posed_norm, stacked = stack_parts(base_norm, posed_norm, views, grounding, ren.ctx, rigid=stiff, device=device)
    t_s5 = time.perf_counter() - t0
    final_parts, glb_path = [norm.denormalize_mesh(posed_norm[k]) for k in sorted(posed_norm)], odir / "assembled.glb"
    if output_mode in ("assembled", "both"):
        E.export_assembled_glb(base_raw, final_parts, glb_path, skeleton=base_asset.skeleton, animations=base_asset.animations)
    info = {name: E.PartExportInfo(kinematic_class="rigid" if pid in stiff else "deformable", deformed=pid not in stiff) for pid in parts_raw for name in (pid, twin_name(pid))}
    sep = (E.export_separated_parts(base_raw, final_parts, odir, scene_name=pdir.name, part_frame=part_frame, skeleton=base_asset.skeleton, animations=base_asset.animations,
                                    base_source_path=pdir / "base.glb", base_asset=base_asset, part_info=info, layer_edges=grounding.layer_edges, side_axis=side_u)
           if output_mode in ("parts", "both") else None)
    report = {"pair": pdir.name, "glb": str(glb_path), "output_mode": output_mode, "separated": sep is not None, "affine": affine, "deform": deform, "stage1_s": round(t_s1, 3), "stage2_s": round(t_s2, 3),
              "stage2b_s": round(t_s2b, 3), "stage3_4_s": round(t_s34, 3), "stage4b_s": round(t_s4b, 3), "stage5_s": round(t_s5, 3), "total_s": round(time.perf_counter() - t_total, 3),
              "stage2b": aimed, "stage4b": reshaped, "stage5": stage5, "stage5b": stacked, "crossings_before": stage5.get("crossings_before", -1), "crossings_after": stage5.get("crossings_after", -1),
              "parts": {k: {"scale": p.scale.tolist(), "translation": p.translation.tolist(), "mirror_pair": p.mirror_pair} for k, p in poses.items()}}
    (odir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
