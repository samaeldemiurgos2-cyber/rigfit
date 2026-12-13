"""Stage 1: Pure silhouette + Sobel-edge + Welsch-RGB shared-scale orthographic camera calibration."""
from __future__ import annotations

from dataclasses import make_dataclass

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt

from rigfit.pipeline import common as C

CalibratedConceptView = make_dataclass(
    "CalibratedConceptView",
    ["name", "rgb", "rgb_t", "fg", "fg_t", "sdf_out", "sdf_out_t", "cam", "base_rgb", "base_alpha", "base_depth"],
)

def picture(rgb: np.ndarray, fg: np.ndarray, device: str) -> dict:
    """What a view holds of its picture (S, S, 3) and of where that shows something (S, S)."""
    sdf = (distance_transform_edt(~fg) - distance_transform_edt(fg)).astype(np.float32)
    return {"rgb": rgb, "rgb_t": torch.tensor(rgb.astype(np.float32) / 255.0, device=device), "fg": fg, "fg_t": torch.tensor(fg.astype(np.float32), device=device), "sdf_out": sdf, "sdf_out_t": torch.tensor(sdf, device=device)}

def square(rgb: np.ndarray) -> np.ndarray:
    """The picture in the middle of a square of the colour of its edge."""
    if (h := rgb.shape[0]) == (w := rgb.shape[1]):
        return rgb
    side = max(w, h)
    out = np.full((side, side, 3), np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], 0), 0), dtype=np.uint8)
    out[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = rgb
    return out

def see_base(base_gpu: C.GpuMesh, cams: list[C.OrthoCamera], ren: C.NvDiffRenderer) -> list[dict]:
    """Per camera, the base as it sees it: a view's base_rgb, base_alpha and base_depth."""
    col, alp, dep = ren.render_views_vcol(base_gpu.verts_full, base_gpu.faces_full, base_gpu.vcol_full, base_gpu.norms_full, cams, resolution=cams[0].img_size, shade=True, antialias=False)
    return [{"base_rgb": (col[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8), "base_alpha": (alp[i, ..., 0] > 0.5).cpu().numpy(),
             "base_depth": torch.where(alp[i, ..., 0] > 0.5, dep[i, ..., 0], torch.full_like(dep[i, ..., 0], 1e6))} for i in range(len(cams))]

def calibrate_base_to_concepts(base_gpu: C.GpuMesh, concepts: dict[str, np.ndarray], up: np.ndarray, fwd: np.ndarray,
                               ren: C.NvDiffRenderer, img_size: int = 512, device: str = "cuda") -> dict[str, CalibratedConceptView]:
    vnames = [vn for vn in C.CARDINAL_VIEWS if vn in concepts]
    V, axes, up_u, rgbs, fgs, x_mids, y_bots, h_fgs = len(vnames), C.build_cardinal_axes(up, fwd), C.unit(up).astype(np.float32), [], [], [], [], []
    for vn in vnames:
        im = Image.fromarray(square(concepts[vn]))
        rgbs.append(rgb := np.asarray(im.resize((img_size, img_size), Image.Resampling.LANCZOS) if im.size != (img_size, img_size) else im, dtype=np.uint8))
        fgs.append(fg := C.extract_foreground_mask(rgb))
        ys, xs = np.where(fg)
        x_mids.append(float(0.5 * (xs.min() + xs.max())) if len(xs) else 0.5 * img_size)
        y_bots.append(float(ys.max()) if len(ys) else 0.9 * img_size)
        h_fgs.append(float(ys.max() - ys.min() + 1) if len(ys) else 0.8 * img_size)
    bv = base_gpu.verts_full.detach().cpu().numpy()
    b_mid, b_up = (0.5 * (bv.min(0) + bv.max(0))).astype(np.float32), bv @ up_u
    ppm_ref, b_bot_rel, y_bot_med = float(np.median(h_fgs)) / max(float(b_up.max() - b_up.min()), 1e-4), float(b_up.min() - float(np.dot(b_mid, up_u))), float(np.median(y_bots))
    held = [picture(r, f, device) for r, f in zip(rgbs, fgs)]
    rgb_full_t, fg_full_t, sdf_full_t = (torch.stack([p[k] for p in held]) for k in ("rgb_t", "fg_t", "sdf_out_t"))
    def _ds(res: int):
        r = F.interpolate(rgb_full_t.permute(0, 3, 1, 2), (res, res), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return (r, F.interpolate(fg_full_t.unsqueeze(1), (res, res), mode="nearest")[:, 0], F.interpolate(sdf_full_t.unsqueeze(1), (res, res), mode="bilinear", align_corners=False)[:, 0] / float(img_size), *C.sobel_xy(r))
    (rgb_128, fg_128, sdf_128, g128x, g128y), (rgb_opt, fg_opt, sdf_opt, t_gx, t_gy) = _ds(128), _ds(256)
    rs, us, ds = (torch.stack([torch.tensor(axes[vn][k], device=device, dtype=torch.float32) for vn in vnames]) for k in (0, 1, 2))
    vp, fp, b_mid_t, z_half = base_gpu.verts_proxy, base_gpu.faces_proxy, torch.tensor(b_mid, device=device, dtype=torch.float32), max(2.5 * float(base_gpu.extent), 1.0)
    sh_vcol = (base_gpu.vcol_proxy.unsqueeze(0) * (0.55 + 0.45 * (base_gpu.norms_proxy.unsqueeze(0) * F.normalize(-ds * 0.85 + us * 0.50, dim=-1)[:, None]).sum(-1, keepdim=True).abs())).clamp(0, 1).contiguous()
    def _ren(log_s_v: torch.Tensor, du_v: torch.Tensor, dv_v: torch.Tensor, res: int):
        hm, rel = 0.5 * float(img_size) / (ppm_ref * torch.exp(log_s_v)), vp.unsqueeze(0) - b_mid_t[None, None]
        x = (rel * rs[:, None]).sum(-1) / hm[:, None] + du_v[:, None]
        clips = torch.stack([x, -(rel * us[:, None]).sum(-1) / hm[:, None] + dv_v[:, None], (rel * ds[:, None]).sum(-1) / z_half, torch.ones_like(x)], -1).contiguous()
        rast, _ = dr.rasterize(ren.ctx, clips, fp, resolution=[res, res])
        m = (rast[..., 3:4] > 0).float()
        return dr.antialias(dr.interpolate(sh_vcol, rast, fp)[0] * m, rast, clips, fp), dr.antialias(m, rast, clips, fp)[..., 0]
    best_sc, du0 = -1e9, np.array([(xm / img_size) * 2.0 - 1.0 for xm in x_mids], dtype=np.float32)
    best_init = (0.0, du0.copy(), np.zeros(V, np.float32))
    with torch.no_grad():
        for sm in (0.58, 0.66, 0.74, 0.82, 0.90, 0.98, 1.05):
            dv_bot = ((y_bot_med / img_size) * 2.0 - 1.0) + (b_bot_rel * ppm_ref * sm / (0.5 * img_size))
            for ddv in (-0.08, -0.04, 0.0, 0.04, 0.08):
                col, alp = _ren(torch.full((V,), float(np.log(sm)), device=device), torch.tensor(du0, device=device), torch.full((V,), float(dv_bot + ddv), device=device), 128)
                a_s, (px, py) = alp.sum() + 1.0, C.sobel_xy(col)
                if (sc := float(0.45 * (alp * fg_128).sum() / (fg_128.sum() + 1.0) + 0.55 * C.sobel_corr(px, py, g128x, g128y, (alp > 0.5).float())
                                - 0.80 * (alp * (1.0 - torch.exp(-((col - rgb_128) ** 2).mean(-1) / 0.025))).sum() / a_s - 14.0 * (alp * F.relu(sdf_128 + 0.004)).sum() / a_s)) > best_sc:
                    best_sc, best_init = sc, (float(np.log(sm)), du0.copy(), np.full(V, float(dv_bot + ddv), dtype=np.float32))
    log_s0, dv0 = torch.tensor(best_init[0], device=device, requires_grad=True), torch.tensor(float(best_init[2][0]), device=device, requires_grad=True)
    dlog_s, ddv, du = torch.zeros(V, device=device, requires_grad=True), torch.zeros(V, device=device, requires_grad=True), torch.tensor(best_init[1], device=device, requires_grad=True)
    opt = torch.optim.Adam([log_s0, dlog_s, du, dv0, ddv], lr=0.012)
    for _ in range(55):
        opt.zero_grad()
        col, alp = _ren(log_s0 + dlog_s, du, dv0 + ddv, 256)
        a_s, (px, py) = alp.sum() + 1.0, C.sobel_xy(col)
        (16.0 * (alp * F.relu(sdf_opt + 0.002)).sum() / a_s + 0.40 * ((1.0 - alp) * fg_opt).mean() + 1.25 * (alp * (1.0 - torch.exp(-((col - rgb_opt) ** 2).mean(-1) / 0.022))).sum() / a_s
         + 0.65 * (1.0 - C.sobel_corr(px, py, t_gx, t_gy, alp.detach())) + 45.0 * (dlog_s ** 2).mean() + 35.0 * (ddv ** 2).mean()).backward()
        opt.step()
    with torch.no_grad():
        ls_f, du_f, dv_f = (log_s0 + dlog_s).cpu().numpy(), du.cpu().numpy(), (dv0 + ddv).cpu().numpy()
        cams = [C.OrthoCamera(vn, axes[vn][0], axes[vn][1], axes[vn][2], (b_mid + (0.5 * img_size / (ppm_ref * np.exp(ls_f[i]))) * (dv_f[i] * axes[vn][1] - du_f[i] * axes[vn][0])).astype(np.float32),
                              float(ppm_ref * np.exp(ls_f[i])), img_size) for i, vn in enumerate(vnames)]
        return {vn: CalibratedConceptView(name=vn, cam=cams[i], **held[i], **seen) for i, (vn, seen) in enumerate(zip(vnames, see_base(base_gpu, cams, ren)))}
