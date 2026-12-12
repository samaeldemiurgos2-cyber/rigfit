"""End-to-end Nuclear Minimalist RigFit 5-stage assembly orchestrator."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rigfit.pipeline import common as C
from rigfit.pipeline import export as E
from rigfit.pipeline.calibrate import calibrate_base_to_concepts
from rigfit.pipeline.deform import deform_contact_parts
from rigfit.pipeline.flex import DEFAULT_FLEX, validate_flex
from rigfit.pipeline.grounding import ground_parts_in_concepts
from rigfit.pipeline.solve_pose import solve_stages3_4


def assemble_scene(pair_dir: str | Path, out_dir: str | Path, *, ren: C.NvDiffRenderer | None = None, device: str = "cuda",
                   output_mode: str = "assembled", part_frame: str = "local", flex: float = DEFAULT_FLEX, img_size: int = 512,
                   gemini_model: str = "gemini-2.5-flash", cache_dir: str | Path | None = None, **_: object) -> dict:
    """Run the full 5-stage Nuclear Minimalist RigFit assembly pipeline."""
    if output_mode not in E.VALID_OUTPUT_MODES or part_frame not in E.VALID_PART_FRAMES:
        raise ValueError(f"Invalid output_mode={output_mode!r} or part_frame={part_frame!r}")
    flex_v, t_total, pdir, odir = validate_flex(flex), time.perf_counter(), Path(pair_dir), Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    base_raw, base_asset, parts_raw, concepts, up_v, fwd_v = C.load_pair_scene(pdir)
    norm, ren = C.compute_scene_normalization(base_raw), ren or C.NvDiffRenderer(device=device)
    base_norm = norm.normalize_mesh(base_raw, recenter_scene=True)
    base_gpu = C.build_gpu_mesh(base_norm, "base", center=False, proxy_faces=12000, device=device)
    part_gpus = {k: C.build_gpu_mesh(m, k, center=True, proxy_faces=8000, device=device) for k, m in parts_raw.items()}
    t0 = time.perf_counter()
    views = calibrate_base_to_concepts(base_gpu, concepts, up_v, fwd_v, ren, img_size=img_size, device=device)
    t_s1, t0 = time.perf_counter() - t0, time.perf_counter()
    grounding = ground_parts_in_concepts(views, parts_raw, cache_dir=Path(cache_dir) if cache_dir is not None else (odir / "cache"), gemini_model=gemini_model, device=device)
    t_s2, t0 = time.perf_counter() - t0, time.perf_counter()
    poses, posed_norm = solve_stages3_4(base_norm, base_gpu, parts_raw, part_gpus, views, grounding, up_v, fwd_v, ren, device=device)
    t_s34, t0, side_u = time.perf_counter() - t0, time.perf_counter(), C.unit(np.cross(up_v, fwd_v))
    def_res = deform_contact_parts(base_norm, posed_norm, grounding, flex=flex_v, side_axis=side_u, device=device)
    t_s5 = time.perf_counter() - t0
    final_parts, glb_path = [norm.denormalize_mesh(def_res.deformed_parts[k]) for k in sorted(def_res.deformed_parts)], odir / "assembled.glb"
    if output_mode in ("assembled", "both"):
        E.export_assembled_glb(base_raw, final_parts, glb_path, skeleton=base_asset.skeleton, animations=base_asset.animations)
    sep = (E.export_separated_parts(base_raw, final_parts, odir, scene_name=pdir.name, part_frame=part_frame, skeleton=base_asset.skeleton, animations=base_asset.animations,
                                    base_source_path=pdir / "base.glb", base_asset=base_asset, layer_edges=grounding.layer_edges, side_axis=side_u) if output_mode in ("parts", "both") else None)
    report = {"pair": pdir.name, "glb": str(glb_path), "output_mode": output_mode, "separated": sep is not None, "stage1_s": round(t_s1, 3), "stage2_s": round(t_s2, 3),
              "stage3_4_s": round(t_s34, 3), "stage5_s": round(t_s5, 3), "total_s": round(time.perf_counter() - t_total, 3), "stage5": def_res.report,
              "crossings_before": def_res.report["crossings_before"], "crossings_after": def_res.report["crossings_after"],
              "parts": {k: {"scale": p.scale.tolist(), "translation": p.translation.tolist(), "mirror_pair": p.mirror_pair} for k, p in poses.items()}}
    (odir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
