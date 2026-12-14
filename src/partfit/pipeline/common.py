"""Core GPU primitives, pure-SciPy masking, voxel proxy simplification, and nvdiffrast rendering."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, make_dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

try:
    import nvdiffrast.torch as dr
except ImportError:  # pragma: no cover
    dr = None

from partfit.codecs.gltf import GltfCodec
from partfit.core.topology import join_meshes
from partfit.core.types import Asset, Mesh

_C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
_AX = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1], "-Z": [0, 0, -1]}
CARDINAL_VIEWS, CANONICAL_BASE_DIAG = ("front", "left", "back", "right"), 2.0
GpuMesh = make_dataclass("GpuMesh", ["name", "mesh", "mid", "extent", "verts_full", "faces_full", "norms_full", "vcol_full", "verts_proxy", "faces_proxy", "norms_proxy", "vcol_proxy"])

def unit(v: np.ndarray) -> np.ndarray:
    return (a := np.asarray(v, dtype=np.float64)) / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
def sobel_xy(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).reshape(-1, 1, img.shape[-3], img.shape[-2])
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device, dtype=img.dtype).view(1, 1, 3, 3)
    return F.conv2d(g, kx, padding=1).reshape(img.shape[:-1]), F.conv2d(g, kx.transpose(-1, -2), padding=1).reshape(img.shape[:-1])
def sobel_corr(px: torch.Tensor, py: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor, w: torch.Tensor, dims=None, unsigned: bool = False) -> torch.Tensor:
    dot = (px * tx + py * ty).abs() if unsigned else (px * tx + py * ty)
    s = (lambda x: x.sum(dims)) if dims is not None else (lambda x: x.sum())
    return s(dot * w) / (torch.sqrt(s((px * px + py * py) * w) + 1e-3) * torch.sqrt(s((tx * tx + ty * ty) * w) + 1e-3))
def _finer(v: np.ndarray, faces: np.ndarray, ids: np.ndarray, attrs: dict[str, np.ndarray], longest: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """The same surface with every triangle that has an edge over `longest` cut in four, until none has: colours are kept per vertex, and large triangles show a texture too."""
    while (big := np.linalg.norm(v[faces] - v[np.roll(faces, -1, 1)], axis=2).max(1) > longest).any():
        (a, b, c), n, k = faces[big].T, len(v), int(big.sum())
        ab, bc, ca = (np.arange(k) + n + i * k for i in range(3))
        v, attrs = (np.concatenate([v, *((v[x] + v[y]) / 2 for x, y in ((a, b), (b, c), (c, a)))]),
                    {key: np.concatenate([x_, *((x_[x] + x_[y]) / 2 for x, y in ((a, b), (b, c), (c, a)))]) for key, x_ in attrs.items()})
        cut = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        faces, ids = np.concatenate([faces[~big], cut]), np.concatenate([ids[~big], np.tile(ids[big], 4)])
    return v, faces, ids, attrs
@lru_cache(maxsize=32)
def _texture(data: bytes, max_res: int) -> np.ndarray:
    """(3, h, w) a texture's colours, no larger than max_res."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((max_res, max_res), Image.Resampling.LANCZOS)
    return np.moveaxis(np.asarray(im, np.float32) / 255.0, 2, 0)
def vertex_colors(mesh: Mesh, faces: np.ndarray, ids: np.ndarray, attrs: dict[str, np.ndarray], max_res: int = 512) -> np.ndarray:
    """(n, 3) the base colour of every vertex, as glTF tells it: the texture of its material, times the material's factor, times the vertex's own colour. (The last two are linear, a texture is sRGB.)"""
    out = np.ones((len(next(iter(attrs.values()))), 3), np.float32)
    for m in np.unique(ids):
        vs, material = np.unique(faces[ids == m]), mesh.materials[m] if m >= 0 else None
        pbr = material.definition.get("pbrMetallicRoughness", {}) if material else {}
        out[vs] *= np.asarray(pbr.get("baseColorFactor", (1.0, 1.0, 1.0))[:3], np.float32) ** (1 / 2.2)
        if (tex := pbr.get("baseColorTexture")) is not None and (uv := attrs.get(f"TEXCOORD_{tex.get('texCoord', 0)}")) is not None:
            picture = _texture(material.textures[tex["index"]].data, max_res)
            at = np.mod(uv[vs], 1.0) * (picture.shape[2] - 1, picture.shape[1] - 1)
            out[vs] *= np.stack([ndimage.map_coordinates(band, at.T[::-1], order=1, mode="nearest") for band in picture], 1)
        if (own := attrs.get("COLOR_0")) is not None:
            out[vs] *= np.clip(own[vs, :3], 0.0, 1.0) ** (1 / 2.2)
    return out
def _sum_at(at: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """(n, 3) the sum of the values (k, 3) given to each of n places."""
    return np.stack([np.bincount(at, weights=x, minlength=n) for x in values.T], 1)
def compute_vertex_normals_np(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = _sum_at(faces.ravel(), np.repeat(fn, 3, axis=0), len(verts))
    return np.where((ln := np.linalg.norm(vn, axis=1, keepdims=True)) > 1e-12, vn / np.maximum(ln, 1e-12), np.array([0.0, 0.0, 1.0])).astype(np.float32)
def simplify_mesh_proxy(mesh: Mesh, target_faces: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    v, f = np.ascontiguousarray(mesh.vertices, dtype=np.float64), np.ascontiguousarray(mesh.faces, dtype=np.int32)
    if len(f) <= target_faces:
        return v.astype(np.float32), f
    vmin, area = v.min(0), float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())
    h = max(float(np.sqrt(2.0 * max(area, 1e-12) / max(target_faces, 64))), float(np.max(v.max(0) - vmin)) / 256.0, 1e-6)
    cell = np.floor((v - vmin) / h).astype(np.int64)
    _, inv, cnt = np.unique(np.ravel_multi_index(cell.T, cell.max(0) + 1), return_inverse=True, return_counts=True)
    vc, fc = _sum_at(inv, v, len(cnt)), inv[f]
    fc = fc[(fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 2] != fc[:, 0])]
    return (v.astype(np.float32), f) if len(fc) < 16 else (np.ascontiguousarray(vc / cnt[:, None], dtype=np.float32), np.ascontiguousarray(fc, dtype=np.int32))
def extract_foreground_mask(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    border = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    lbl, _ = ndimage.label(np.linalg.norm(f - bg[None, None], axis=-1) < float(np.clip(np.linalg.norm(np.median(np.abs(border - bg), axis=0)) * 4.5 + 8.0, 10.0, 26.0)))
    bl = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    fl, nf = ndimage.label(fg := ~np.isin(lbl, bl[bl > 0]), structure=np.ones((3, 3), dtype=int))
    return np.isin(fl, np.flatnonzero((sz := np.bincount(fl.ravel())[1:]) >= max(16, int(0.002 * sz.max()))) + 1) if nf > 1 else fg
@dataclass(frozen=True)
class SceneNormalization:
    center: np.ndarray
    scale: float
    target_diag: float = CANONICAL_BASE_DIAG
    def normalize_mesh(self, mesh: Mesh, recenter_scene: bool = True) -> Mesh:
        v = np.asarray(mesh.vertices, dtype=np.float64)
        return replace(mesh, vertices=np.ascontiguousarray(((v - self.center) if recenter_scene else v) / max(float(self.scale), 1e-9), dtype=np.float64))
    def denormalize_mesh(self, mesh: Mesh) -> Mesh:
        return replace(mesh, vertices=np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float64) * float(self.scale) + self.center, dtype=np.float64))
def compute_scene_normalization(base_mesh: Mesh, target_diag: float = CANONICAL_BASE_DIAG) -> SceneNormalization:
    v = np.asarray(base_mesh.vertices, dtype=np.float64)
    return SceneNormalization(0.5 * (v.min(0) + v.max(0)), max(float(np.linalg.norm(v.max(0) - v.min(0))), 1e-6) / float(target_diag), float(target_diag))
def build_gpu_mesh(mesh: Mesh, name: str, center: bool = True, proxy_faces: int = 10000, device: str = "cuda") -> GpuMesh:
    v_raw, f_raw = np.ascontiguousarray(mesh.vertices, dtype=np.float32), np.ascontiguousarray(mesh.faces, dtype=np.int32)
    mid = (0.5 * (v_raw.min(0) + v_raw.max(0))).astype(np.float32) if center else np.zeros(3, dtype=np.float32)
    v_c, size = np.ascontiguousarray(v_raw - mid, dtype=np.float32), float(np.max(v_raw.max(0) - v_raw.min(0)))
    attrs = {k: (a / np.iinfo(a.dtype).max if a.dtype.kind == "u" else a).astype(np.float32) for k, a in mesh.attributes.items() if k.startswith(("TEXCOORD_", "COLOR_0"))}
    v_f, f_f, ids, attrs = _finer(v_c, f_raw, mesh.material_ids, attrs | {"n": compute_vertex_normals_np(v_c, f_raw)}, size / 100)
    vc_full, (vp_raw, fp) = vertex_colors(mesh, f_f, ids, attrs), simplify_mesh_proxy(mesh, target_faces=proxy_faces)
    vp = np.ascontiguousarray(vp_raw - mid, dtype=np.float32)
    n_p, vc_p = compute_vertex_normals_np(vp, fp), np.ascontiguousarray(vc_full[cKDTree(v_f).query(vp, k=1)[1]], dtype=np.float32)
    return GpuMesh(name, mesh, mid, size, *(torch.tensor(a, device=device) for a in (v_f, np.ascontiguousarray(f_f, dtype=np.int32), attrs["n"], vc_full, vp, fp, n_p, vc_p)))
def rodrigues_t(aa: torch.Tensor, max_rad: float | None = 0.85) -> torch.Tensor:
    ang = torch.sqrt((aa * aa).sum(-1, keepdim=True) + 1e-12)
    v = aa * (max_rad * torch.tanh(ang / max(max_rad, 1e-4)) / ang) if max_rad is not None else aa
    th2 = (v * v).sum(-1, keepdim=True)
    th, small = torch.sqrt(th2 + 1e-12), th2 < 1e-6
    a, b = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th), torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / th2.clamp(min=1e-12))
    vx, vy, vz, z = v[..., 0], v[..., 1], v[..., 2], torch.zeros_like(v[..., 0])
    K = torch.stack([torch.stack([z, -vz, vy], -1), torch.stack([vz, z, -vx], -1), torch.stack([-vy, vx, z], -1)], -2)
    return torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K) + a[..., None] * K + b[..., None] * (K @ K)
@dataclass
class OrthoCamera:
    name: str
    right: np.ndarray
    up: np.ndarray
    ray: np.ndarray
    center_3d: np.ndarray
    px_per_m: float
    img_size: int
    z_half: float | None = None
    @property
    def effective_z_half(self) -> float:
        return float(self.z_half) if self.z_half and float(self.z_half) > 0 else max(2.5 * self.img_size / max(float(self.px_per_m), 1e-8), 1e-3)
    def world_to_clip(self, verts: torch.Tensor, z_half: float | None = None) -> torch.Tensor:
        r, u, d, c = (torch.tensor(a, device=verts.device, dtype=verts.dtype) for a in (self.right, self.up, self.ray, self.center_3d))
        hm, zh, rel = 0.5 * self.img_size / float(self.px_per_m), float(z_half) if z_half is not None else self.effective_z_half, verts - c
        return torch.stack([(rel * r).sum(-1) / hm, -(rel * u).sum(-1) / hm, (rel * d).sum(-1) / zh, torch.ones_like(rel[..., 0])], -1)
    def world_to_px(self, pts: np.ndarray) -> np.ndarray:
        rel, h = pts - self.center_3d[None], 0.5 * self.img_size
        return np.stack([h + self.px_per_m * (rel @ self.right), h - self.px_per_m * (rel @ self.up)], axis=-1)
def build_cardinal_axes(up: np.ndarray, fwd: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    u = unit(up)
    f = unit(fwd - u * float(np.dot(fwd, u)))
    s = unit(np.cross(u, f))
    return {"front": (s, u, -f), "back": (-s, u, f), "left": (-f, u, -s), "right": (f, u, s)}
class NvDiffRenderer:
    def __init__(self, device: str = "cuda"):
        if dr is None:
            raise ImportError("nvdiffrast is required for GPU rendering.")
        self.device, self.ctx = device, dr.RasterizeCudaContext()
    def render_views_vcol(self, verts_world: torch.Tensor, faces: torch.Tensor, vcol: torch.Tensor, norms_world: torch.Tensor | None,
                          cams: Sequence[OrthoCamera], resolution: int = 512, shade: bool = True, antialias: bool = True, bg_color: float = 0.0):
        c, a, d = self.render_poses_multiview_vcol(verts_world.unsqueeze(0), faces, vcol, norms_world.unsqueeze(0) if norms_world is not None else None,
                                                   cams, resolution=resolution, shade=shade, bg_color=bg_color, antialias=antialias)
        return c[0], a[0].unsqueeze(-1), d[0].unsqueeze(-1)
    def render_poses_multiview_vcol(self, verts_poses: torch.Tensor, faces: torch.Tensor, vcol: torch.Tensor, norms_poses: torch.Tensor | None,
                                    cams: Sequence[OrthoCamera], resolution: int = 160, shade: bool = True, bg_color: float = 0.0, antialias: bool = False):
        (P, Vm, _), V, dev, dt = verts_poses.shape, len(cams), verts_poses.device, verts_poses.dtype
        rs, us, ds, cs = (torch.stack([torch.tensor(getattr(c, k), device=dev, dtype=dt) for c in cams]) for k in ("right", "up", "ray", "center_3d"))
        hms, zhs = torch.tensor([0.5 * c.img_size / float(c.px_per_m) for c in cams], device=dev, dtype=dt).view(1, V, 1), torch.tensor([c.effective_z_half for c in cams], device=dev, dtype=dt).view(1, V, 1)
        rel = verts_poses[:, None] - cs[None, :, None]
        clips = torch.stack([(rel * rs[None, :, None]).sum(-1) / hms, -(rel * us[None, :, None]).sum(-1) / hms, (rel * ds[None, :, None]).sum(-1) / zhs, torch.ones((P, V, Vm), device=dev, dtype=dt)], -1).reshape(P * V, Vm, 4).contiguous()
        vb = vcol.view(1, 1, Vm, 3).expand(P, V, Vm, 3)
        if norms_poses is not None and shade:
            vb = (vb * (0.55 + 0.45 * (norms_poses[:, None] * F.normalize(-ds * 0.85 + us * 0.50, dim=-1)[None, :, None]).sum(-1, keepdim=True).abs())).clamp(0, 1)
        rast, _ = dr.rasterize(self.ctx, clips, faces, resolution=[resolution, resolution])
        alp = (rast[..., 3:4] > 0).float()
        col = dr.interpolate(vb.reshape(P * V, Vm, 3).contiguous(), rast, faces)[0] * alp + bg_color * (1.0 - alp)
        if antialias:
            col, alp = dr.antialias(col, rast, clips, faces), dr.antialias(alp, rast, clips, faces)
        return col.view(P, V, resolution, resolution, 3), alp[..., 0].view(P, V, resolution, resolution), rast[..., 2].view(P, V, resolution, resolution)
    def render_joint_scene(self, verts_list: Sequence[torch.Tensor], faces_list: Sequence[torch.Tensor], attrs_list: Sequence[torch.Tensor], cams: Sequence[OrthoCamera], resolution: int = 512, antialias: bool = True):
        v_cat, a_cat, fp, off = torch.cat(verts_list, 0), torch.cat(attrs_list, 0), [], 0
        for vi, fi in zip(verts_list, faces_list):
            fp.append(fi + off)
            off += vi.shape[0]
        f_cat, clips = torch.cat(fp, 0).contiguous(), torch.stack([cam.world_to_clip(v_cat) for cam in cams], 0).contiguous()
        rast, _ = dr.rasterize(self.ctx, clips, f_cat, resolution=[resolution, resolution])
        alp = (rast[..., 3:4] > 0).float()
        out = dr.interpolate(a_cat.unsqueeze(0).expand(len(cams), -1, -1).contiguous(), rast, f_cat)[0] * alp
        return (dr.antialias(out, rast, clips, f_cat), dr.antialias(alp, rast, clips, f_cat), rast[..., 2:3]) if antialias else (out, alp, rast[..., 2:3])
def one_mesh(asset: Asset, name: str) -> Mesh:
    """All of the asset's meshes as one of that name; a single one as it is."""
    return join_meshes(asset.meshes, name) if len(asset.meshes) > 1 else asset.meshes[0]
def picture_on_grey(path: Path) -> np.ndarray:
    """(H, W, 3) the picture; where it is transparent, grey."""
    im = Image.open(path).convert("RGBA")
    return np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, (128, 128, 128, 255)), im).convert("RGB"))
def load_pair_scene(pair_dir: str | Path) -> tuple[Mesh, object, dict[str, Mesh], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    pdir, codec = Path(pair_dir), GltfCodec()
    meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
    up, fwd = _C @ np.array(_AX[meta["up_axis"]], dtype=np.float64), _C @ np.array(_AX[meta["forward_axis"]], dtype=np.float64)
    concepts = {vn: picture_on_grey(pdir / "views" / f"{vn}.png") for vn in CARDINAL_VIEWS if (pdir / "views" / f"{vn}.png").exists()}
    base_asset = codec.read(pdir / "base.glb")
    parts = {p.stem: replace(one_mesh(codec.read(p), p.stem), name=p.stem) for p in sorted((pdir / "parts_raw").glob("*.glb"))}
    return one_mesh(base_asset, "base"), base_asset, parts, concepts, up, fwd
def transform_mesh_aniso(mesh: Mesh, rot: np.ndarray, scale: np.ndarray, center_old: np.ndarray, trans: np.ndarray) -> Mesh:
    v_new, attrs = ((mesh.vertices - center_old[None]) * scale[None]) @ rot.T + trans[None], dict(mesh.attributes)
    inv_s, det_j = 1.0 / np.maximum(np.abs(scale), 1e-6) * np.where(scale < 0, -1.0, 1.0), float(np.linalg.det(rot)) * float(np.prod(scale))
    faces, n_new = (mesh.faces[:, [0, 2, 1]].copy() if det_j < 0 else mesh.faces), None
    if "NORMAL" in attrs:
        n_new = attrs["NORMAL"] = unit(-((attrs["NORMAL"][:, :3] * inv_s[None]) @ rot.T) if det_j < 0 else ((attrs["NORMAL"][:, :3] * inv_s[None]) @ rot.T))
    if "TANGENT" in attrs:
        t, td = attrs["TANGENT"], (attrs["TANGENT"][:, :3] * scale[None]) @ rot.T
        td = td - np.sum(td * n_new, axis=1, keepdims=True) * n_new if (n_new is not None and len(n_new) == len(td)) else td
        attrs["TANGENT"] = np.column_stack((unit(td), t[:, 3] * (-1.0 if det_j < 0 else 1.0)))
    return replace(mesh, vertices=v_new, faces=faces, attributes=attrs)
