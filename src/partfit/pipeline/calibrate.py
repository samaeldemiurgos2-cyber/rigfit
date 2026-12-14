"""Stage 1: Pure silhouette + Sobel-edge + Welsch-RGB shared-scale orthographic camera calibration."""
from __future__ import annotations

from dataclasses import make_dataclass

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt

from partfit.pipeline import common as C
from partfit.pipeline.features import patches

CalibratedConceptView = make_dataclass(
    "CalibratedConceptView",
    ["name", "rgb", "rgb_t", "fg", "fg_t", "sdf_out", "sdf_out_t", "cam", "base_rgb", "base_alpha", "base_depth"],
)

def picture(rgb: np.ndarray, fg: np.ndarray, device: str) -> dict:
    """What a view holds of its picture (S, S, 3) and of where that shows something (S, S)."""
    sdf = (distance_transform_edt(~fg) - distance_transform_edt(fg)).astype(np.float32)
    return {"rgb": rgb, "rgb_t": torch.tensor(rgb.astype(np.float32) / 255.0, device=device), "fg": fg, "fg_t": torch.tensor(fg.astype(np.float32), device=device), "sdf_out": sdf, "sdf_out_t": torch.tensor(sdf, device=device)}

def paper(pictures: torch.Tensor) -> torch.Tensor:
    """(V, 3) what each of the pictures (V, H, W, 3) is drawn on: the colour of its edge."""
    return torch.cat([pictures[:, 0], pictures[:, -1], pictures[:, :, 0], pictures[:, :, -1]], 1).median(1).values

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

COLOUR = 0.022  # the mean squared difference at which two colours stop being alike

def _everywhere(col: torch.Tensor, alp: torch.Tensor, rgb: torch.Tensor, fg: torch.Tensor, sdf: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor) -> torch.Tensor:
    """Per view, how much of the subject a drawing of the base, (V, R, R, 3) colours and (V, R, R) outline, explains at every place it may be moved to: the share of
    its pixels that get their colour, and those that get their edges, less what the drawing shows outside of it. (V, 2R, 2R), by how many pixels down and right it
    is moved, from 2R counting back."""
    R = alp.shape[-1]
    def slide(a: torch.Tensor, b: torch.Tensor, beyond: float = 0.0) -> torch.Tensor:  # the sum of a * b for every place of a; outside of it the picture is `beyond`
        return torch.fft.irfft2(torch.fft.rfft2(a, s=(2 * R, 2 * R)).conj() * torch.fft.rfft2(F.pad(b, (0, R, 0, R), value=beyond)), s=(2 * R, 2 * R))
    on, (gx, gy) = (alp > 0.5).float(), C.sobel_xy(col)
    edges = (slide(gx * on, tx) + slide(gy * on, ty)) / (((gx * gx + gy * gy) * on).sum((1, 2)).view(-1, 1, 1) * slide(on, tx * tx + ty * ty).clamp(min=0.0) + 1e-3).sqrt()
    # How alike two colours are is a sum of products of waves of either (random Fourier features), and so can be slid too.
    waves = torch.randn((3, 32), generator=torch.Generator().manual_seed(0)).to(col) * (2.0 / (3.0 * COLOUR)) ** 0.5
    alike = sum(slide(alp * torch.cos(a), torch.cos(b)) + slide(alp * torch.sin(a), torch.sin(b)) for a, b in zip((col @ waves).unbind(-1), (rgb @ waves).unbind(-1))) / 32.0
    return (alike + edges * slide(alp, fg) - 14.0 * slide(alp, F.relu(sdf), 1.0)) / (fg.sum((1, 2)).view(-1, 1, 1) + 1.0)

def calibrate_base_to_concepts(base_gpu: C.GpuMesh, concepts: dict[str, np.ndarray], up: np.ndarray, fwd: np.ndarray,
                               ren: C.NvDiffRenderer, img_size: int = 512, device: str = "cuda") -> dict[str, CalibratedConceptView]:
    vnames = [vn for vn in C.CARDINAL_VIEWS if vn in concepts]
    V, axes, up_u, rgbs, fgs = len(vnames), C.build_cardinal_axes(up, fwd), C.unit(up).astype(np.float32), [], []
    for vn in vnames:
        im = Image.fromarray(square(concepts[vn]))
        rgbs.append(rgb := np.asarray(im.resize((img_size, img_size), Image.Resampling.LANCZOS) if im.size != (img_size, img_size) else im, dtype=np.uint8))
        fgs.append(C.extract_foreground_mask(rgb))
    bv = base_gpu.verts_full.detach().cpu().numpy()
    b_mid, b_up = (0.5 * (bv.min(0) + bv.max(0))).astype(np.float32), bv @ up_u
    # A picture as high as the base: sizes are told from there.
    ppm_ref = img_size / max(float(b_up.max() - b_up.min()), 1e-4)
    held = [picture(r, f, device) for r, f in zip(rgbs, fgs)]
    rgb_full_t, fg_full_t, sdf_full_t = (torch.stack([p[k] for p in held]) for k in ("rgb_t", "fg_t", "sdf_out_t"))
    def _ds(res: int):
        r = F.interpolate(rgb_full_t.permute(0, 3, 1, 2), (res, res), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return (r, F.interpolate(fg_full_t.unsqueeze(1), (res, res), mode="nearest")[:, 0], F.interpolate(sdf_full_t.unsqueeze(1), (res, res), mode="bilinear", align_corners=False)[:, 0] / float(img_size), *C.sobel_xy(r))
    (rgb_128, fg_128, sdf_128, g128x, g128y), (rgb_opt, fg_opt, sdf_opt, t_gx, t_gy) = _ds(128), _ds(256)
    rs, us, ds = (torch.stack([torch.tensor(axes[vn][k], device=device, dtype=torch.float32) for vn in vnames]) for k in (0, 1, 2))
    vp, fp, b_mid_t, z_half = base_gpu.verts_proxy, base_gpu.faces_proxy, torch.tensor(b_mid, device=device, dtype=torch.float32), max(2.5 * float(base_gpu.extent), 1.0)
    sh_vcol = (base_gpu.vcol_proxy.unsqueeze(0) * (0.55 + 0.45 * (base_gpu.norms_proxy.unsqueeze(0) * F.normalize(-ds * 0.85 + us * 0.50, dim=-1)[:, None]).sum(-1, keepdim=True).abs())).clamp(0, 1).contiguous()
    def _ren(log_s: torch.Tensor, du: torch.Tensor, dv: torch.Tensor, res: int):  # (N, V) each -> (N, V, res, res, 3) colours and (N, V, res, res) outlines
        hm, rel = (0.5 * float(img_size) / (ppm_ref * torch.exp(log_s)))[..., None], vp - b_mid_t
        x, y, z = (rs @ rel.T) / hm + du[..., None], -(us @ rel.T) / hm + dv[..., None], ((ds @ rel.T) / z_half).expand(len(du), -1, -1)
        clips = torch.stack([x, y, z, torch.ones_like(x)], -1).flatten(0, 1).contiguous()
        rast, _ = dr.rasterize(ren.ctx, clips, fp, resolution=[res, res])
        m = (rast[..., 3:4] > 0).float()
        return dr.antialias(dr.interpolate(sh_vcol.repeat(len(du), 1, 1), rast, fp)[0] * m, rast, clips, fp).unflatten(0, (-1, V)), dr.antialias(m, rast, clips, fp)[..., 0].unflatten(0, (-1, V))
    # The base may be any share of the subject, and stand anywhere in each picture. In each of many sizes, the same in all views, it starts where it explains the
    # pictures best of all places; all are refined, and the one is taken with which the bare base looks most like the pictures.
    with torch.no_grad():
        log_s0 = torch.arange(np.log(0.1), np.log(1.5), 0.1, device=device)[:, None]
        cols, alps = _ren(log_s0.expand(-1, V), *torch.zeros((2, len(log_s0), V), device=device), 128)
        at = torch.stack([_everywhere(c, a, rgb_128, fg_128, sdf_128, g128x, g128y).flatten(1).argmax(1) for c, a in zip(cols, alps)])
    log_s0, dlog_s = log_s0.requires_grad_(), torch.zeros((len(log_s0), V), device=device, requires_grad=True)
    du, dv = ((((a + 128) % 256 - 128) / 64.0).requires_grad_() for a in (at % 256, at // 256))
    opt, t_w = torch.optim.Adam([log_s0, dlog_s, du, dv], lr=0.012), (1, 2, 3)
    for _ in range(55):
        opt.zero_grad()
        col, alp = _ren(log_s0 + dlog_s, du, dv, 256)
        a_s, (px, py) = alp.sum(t_w) + 1.0, C.sobel_xy(col)
        (16.0 * (alp * F.relu(sdf_opt + 0.002)).sum(t_w) / a_s + 0.40 * ((1.0 - alp) * fg_opt).mean(t_w) + 1.25 * (alp * (1.0 - torch.exp(-((col - rgb_opt) ** 2).mean(-1) / COLOUR))).sum(t_w) / a_s
         + 0.65 * (1.0 - C.sobel_corr(px, py, t_gx, t_gy, alp.detach(), t_w)) + 45.0 * (dlog_s ** 2).mean(1)).sum().backward()
        opt.step()
    with torch.no_grad():
        col, alp = _ren(log_s0 + dlog_s, du, dv, 256)
        shown, pictures = torch.where(alp[..., None] > 0.5, col, paper(rgb_opt)[:, None, None]).permute(0, 1, 4, 2, 3), patches(rgb_opt.permute(0, 3, 1, 2))
        k = int(torch.stack([(patches(one) * pictures).sum(-1).mean() for one in shown]).argmax())
        ls_f, du_f, dv_f = (a[k].cpu().numpy() for a in (log_s0 + dlog_s, du, dv))
        cams = [C.OrthoCamera(vn, axes[vn][0], axes[vn][1], axes[vn][2], (b_mid + (0.5 * img_size / (ppm_ref * np.exp(ls_f[i]))) * (dv_f[i] * axes[vn][1] - du_f[i] * axes[vn][0])).astype(np.float32),
                              float(ppm_ref * np.exp(ls_f[i])), img_size) for i, vn in enumerate(vnames)]
        return {vn: CalibratedConceptView(name=vn, cam=cams[i], **held[i], **seen) for i, (vn, seen) in enumerate(zip(vnames, see_base(base_gpu, cams, ren)))}
