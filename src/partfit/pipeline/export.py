"""Export assembled or separated-part GLB assets with a glTF-space placement manifest.

This module intentionally uses only NumPy, SciPy, and pure-Python ``partfit.core`` /
``partfit.codecs`` primitives so separated export and manifest loading work on both
CPU-only and GPU installations.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from partfit.codecs.gltf import GltfCodec
from partfit.core.topology import join_meshes
from partfit.core.transforms import transform_mesh, trs
from partfit.core.types import Animation, Asset, Mesh, Skeleton

__all__ = [
    "ASSEMBLY_SCHEMA_VERSION",
    "GLTF_COORDINATE_SYSTEM",
    "GLTF_TO_SOLVER",
    "SOLVER_TO_GLTF",
    "VALID_OUTPUT_MODES",
    "VALID_PART_FRAMES",
    "OutputMode",
    "PartExportInfo",
    "PartFrame",
    "compute_layer_indices",
    "export_assembled_glb",
    "export_separated_parts",
    "extract_part_local_mesh_and_pose",
    "load_separated_assembly",
    "reconstruct_part_world_mesh",
    "solver_se3_to_gltf",
]

OutputMode = Literal["assembled", "parts", "both"]
PartFrame = Literal["local", "world"]

ASSEMBLY_SCHEMA_VERSION = "1.1"
VALID_OUTPUT_MODES: tuple[str, ...] = ("assembled", "parts", "both")
VALID_PART_FRAMES: tuple[str, ...] = ("local", "world")

GLTF_COORDINATE_SYSTEM: dict[str, str] = {
    "handedness": "right",
    "up_axis": "+Y",
    "forward_axis": "+Z",
    "units": "meters",
    "quaternion_order": "xyzw",
    "matrix_order": "row_major",
}

# Exact orthogonal basis change matching partfit.codecs.gltf._C:
# glTF (+Y up, +Z forward) -> solver (+Z up, -Y forward).
GLTF_TO_SOLVER = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
SOLVER_TO_GLTF = GLTF_TO_SOLVER.T

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class PartExportInfo:
    """What the manifest says about one part besides its geometry."""

    kinematic_class: str = "rigid"
    deformed: bool = False
    rotation_solver: np.ndarray | None = None


def _clean_float(val: float) -> float:
    f = float(val)
    return 0.0 if abs(f) < 1e-12 else f


def _vec_list(arr: np.ndarray) -> list[float]:
    return [_clean_float(x) for x in np.asarray(arr, dtype=np.float64).ravel()]


def _mat4_list(mat: np.ndarray) -> list[list[float]]:
    m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    return [[_clean_float(v) for v in row] for row in m]


def _project_so3(rot: np.ndarray | None) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation matrix in SO(3) (det == +1)."""
    if rot is None:
        return np.eye(3, dtype=np.float64)
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError(f"Expected finite (3, 3) rotation matrix, got shape {r.shape}")
    u, _, vt = np.linalg.svd(r)
    q = u @ vt
    if np.linalg.det(q) < 0.0:
        u[:, -1] *= -1.0
        q = u @ vt
    return q


def _canonical_quat_xyzw(rot_3x3: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rot_3x3).as_quat().astype(np.float64)
    n = float(np.linalg.norm(q))
    if n > 0.0:
        q /= n
    if q[3] < -1e-12:
        q = -q
    elif abs(q[3]) <= 1e-12:
        for comp in q[:3]:
            if abs(comp) > 1e-12:
                if comp < 0.0:
                    q = -q
                break
    return q


def compute_layer_indices(
    part_names: Sequence[str],
    layer_edges: Sequence[tuple[str, str]],
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Compute per-part ``layer_index`` (0 = innermost over base) and sorted ``layer_over`` lists."""
    names = list(part_names)
    over: dict[str, set[str]] = {n: set() for n in names}

    for outer, inner in layer_edges:
        if outer in over and inner in over and outer != inner:
            over[outer].add(inner)

    memo: dict[str, int] = {}

    def _depth(node: str, visiting: set[str]) -> int:
        if node in memo:
            return memo[node]
        under = [u for u in over[node] if u not in visiting]
        if not under:
            memo[node] = 0
            return 0
        next_visiting = visiting | {node}
        d = 1 + max(_depth(u, next_visiting) for u in under)
        memo[node] = d
        return d

    for n in names:
        _depth(n, set())

    layer_over = {n: sorted(over[n]) for n in names}
    return memo, layer_over


def extract_part_local_mesh_and_pose(
    world_mesh: Mesh,
    rot_solver: np.ndarray | None = None,
) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """Pull a world-space mesh into a centered local frame aligned with ``rot_solver``.

    Returns ``(local_mesh, R_sol, t_sol)`` in solver space such that:
      - ``local_mesh`` has its local AABB strictly centered at ``(0, 0, 0)``,
      - ``R_sol`` is in SO(3) (det == +1), and
      - ``apply(T_sol, local_mesh.vertices) == world_mesh.vertices`` to floating-point precision.
    """
    r_sol = _project_so3(rot_solver)
    unrotated = np.asarray(world_mesh.vertices, dtype=np.float64) @ r_sol
    c_loc = 0.5 * (unrotated.min(axis=0) + unrotated.max(axis=0))
    t_sol = r_sol @ c_loc

    inv_t = np.eye(4, dtype=np.float64)
    inv_t[:3, :3] = r_sol.T
    inv_t[:3, 3] = -c_loc
    local_mesh = transform_mesh(world_mesh, inv_t)
    return local_mesh, r_sol, t_sol


def solver_se3_to_gltf(rot_solver: np.ndarray, trans_solver: np.ndarray) -> dict[str, Any]:
    """Convert a solver-space SE(3) rigid pose to glTF 2.0 (+Y up, +Z forward, meters)."""
    r_sol = _project_so3(rot_solver)
    t_sol = np.asarray(trans_solver, dtype=np.float64).reshape(3)
    mat_sol = np.eye(4, dtype=np.float64)
    mat_sol[:3, :3] = r_sol
    mat_sol[:3, 3] = t_sol

    mat_gltf = SOLVER_TO_GLTF @ mat_sol @ GLTF_TO_SOLVER
    r_gltf = _project_so3(mat_gltf[:3, :3])
    t_gltf = mat_gltf[:3, 3]
    quat_xyzw = _canonical_quat_xyzw(r_gltf)

    mat_clean = np.eye(4, dtype=np.float64)
    mat_clean[:3, :3] = r_gltf
    mat_clean[:3, 3] = t_gltf
    return {
        "position": _vec_list(t_gltf),
        "rotation_quat_xyzw": _vec_list(quat_xyzw),
        "scale": [1.0, 1.0, 1.0],
        "matrix_4x4": _mat4_list(mat_clean),
    }


def _identity_gltf_pose() -> dict[str, Any]:
    return {
        "position": [0.0, 0.0, 0.0],
        "rotation_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
        "matrix_4x4": _mat4_list(np.eye(4, dtype=np.float64)),
    }


def _gltf_bounds(meshes: Sequence[Mesh]) -> dict[str, list[float]]:
    verts = np.vstack([np.asarray(m.vertices, dtype=np.float64) for m in meshes])
    v_gltf = verts @ SOLVER_TO_GLTF[:3, :3].T
    return {
        "min": _vec_list(v_gltf.min(axis=0)),
        "max": _vec_list(v_gltf.max(axis=0)),
    }


def _unique_safe_filenames(names: Sequence[str]) -> list[str]:
    used: set[str] = set()
    out: list[str] = []
    for idx, raw in enumerate(names, start=1):
        stem = _SAFE_STEM_RE.sub("_", str(raw).strip()).strip("._") or f"part_{idx}"
        cand = stem
        suffix = 2
        while cand.lower() in used:
            cand = f"{stem}_{suffix}"
            suffix += 1
        used.add(cand.lower())
        out.append(f"{cand}.glb")
    return out


def export_assembled_glb(
    base_mesh: Mesh,
    part_meshes: Sequence[Mesh],
    out_path: str | Path,
    skeleton: Skeleton | None = None,
    animations: Sequence[Animation] = (),
) -> Path:
    """Export one multi-node PBR assembled GLB (base mesh + all fitted parts)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bm = base_mesh
    if skeleton is None and bm.skin is not None:
        bm = replace(bm, skin=None)
    clean_parts = [replace(m, skin=None) if m.skin is not None else m for m in part_meshes]
    clips = tuple(animations) if skeleton is not None else ()
    GltfCodec().write(out_p, Asset(meshes=(bm, *clean_parts), skeleton=skeleton, animations=clips))
    return out_p


def export_separated_parts(
    base_mesh: Mesh,
    part_meshes: Sequence[Mesh],
    out_dir: str | Path,
    *,
    scene_name: str = "",
    part_frame: PartFrame = "local",
    skeleton: Skeleton | None = None,
    animations: Sequence[Animation] = (),
    base_source_path: str | Path | None = None,
    base_asset: Asset | None = None,
    part_info: Mapping[str, PartExportInfo] | None = None,
    layer_edges: Sequence[tuple[str, str]] = (),
    manifest_filename: str = "assembly.json",
) -> dict[str, Any]:
    """Export ``base.glb``, per-part ``parts/<name>.glb`` files, and ``assembly.json``.

    Each part GLB has its size and its changed shape baked into its geometry, so ``assembly.json``
    records clean proper SE(3) placements (``det == +1``, ``scale == [1, 1, 1]``) in glTF 2.0 coordinates.

    - ``part_frame="local"``: each ``parts/<name>.glb`` is centered at ``(0, 0, 0)`` in its
      local rigid frame and ``assembly.json`` gives the exact SE(3) transform to place it.
    - ``part_frame="world"``: each ``parts/<name>.glb`` has base-aligned world vertices and
      ``assembly.json`` gives identity placement transforms plus ``world_pivot`` /
      ``world_orientation_quat_xyzw`` metadata.
    """
    if part_frame not in VALID_PART_FRAMES:
        raise ValueError(f"Invalid part_frame {part_frame!r}; expected one of {VALID_PART_FRAMES}")

    odir = Path(out_dir)
    parts_dir = odir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    codec = GltfCodec()

    # 1. Preserve original base.glb verbatim when available, otherwise serialize base_asset/base_mesh
    base_out = odir / "base.glb"
    base_src = Path(base_source_path) if base_source_path is not None else None
    if base_src is not None and base_src.is_file() and base_src.suffix.lower() == ".glb":
        if base_src.resolve() != base_out.resolve():
            shutil.copy2(base_src, base_out)
    elif base_asset is not None:
        codec.write(base_out, base_asset)
    else:
        bm = base_mesh if skeleton is not None or base_mesh.skin is None else replace(base_mesh, skin=None)
        clips = tuple(animations) if skeleton is not None else ()
        codec.write(base_out, Asset(meshes=(bm,), skeleton=skeleton, animations=clips))

    base_meshes_for_bounds = base_asset.meshes if base_asset is not None else (base_mesh,)
    base_bounds = _gltf_bounds(base_meshes_for_bounds)
    eff_skel = base_asset.skeleton if base_asset is not None else skeleton
    eff_anims = base_asset.animations if base_asset is not None else tuple(animations)
    base_skinned = any(m.skin is not None for m in base_meshes_for_bounds) and eff_skel is not None

    # 2. Compute expanded layer DAG metadata
    info_map = dict(part_info or {})
    part_names = [m.name for m in part_meshes]
    layer_indices, layer_over = compute_layer_indices(part_names, layer_edges)
    filenames = _unique_safe_filenames(part_names)

    # 3. Export each part GLB and record its exact glTF placement transform + semantic metadata
    part_entries: list[dict[str, Any]] = []
    part_files: dict[str, Path] = {}

    for m_raw, fname in zip(part_meshes, filenames, strict=True):
        m_world = replace(m_raw, skin=None) if m_raw.skin is not None else m_raw
        info = info_map.get(m_world.name, PartExportInfo())

        m_local, r_sol, t_sol = extract_part_local_mesh_and_pose(m_world, info.rotation_solver)
        world_pose_gltf = solver_se3_to_gltf(r_sol, t_sol)

        m_export = m_local if part_frame == "local" else m_world
        part_path = parts_dir / fname
        codec.write(part_path, Asset(meshes=(m_export,)))
        part_files[m_world.name] = part_path

        placement = world_pose_gltf if part_frame == "local" else _identity_gltf_pose()
        entry: dict[str, Any] = {
            "name": m_world.name,
            "file": f"parts/{fname}",
            "source_part": f"{m_world.name}.glb",
            "kinematic_class": info.kinematic_class,
            "deformed": bool(info.deformed),
            "layer_index": int(layer_indices.get(m_world.name, 0)),
            "layer_over": list(layer_over.get(m_world.name, [])),
            "position": placement["position"],
            "rotation_quat_xyzw": placement["rotation_quat_xyzw"],
            "scale": placement["scale"],
            "matrix_4x4": placement["matrix_4x4"],
            "world_pivot": world_pose_gltf["position"],
            "world_orientation_quat_xyzw": world_pose_gltf["rotation_quat_xyzw"],
            "bounds_local": _gltf_bounds((m_export,)),
            "bounds_world": _gltf_bounds((m_world,)),
            "vertices": int(len(m_export.vertices)),
            "faces": int(len(m_export.faces)),
        }

        part_entries.append(entry)

    manifest: dict[str, Any] = {
        "schema_version": ASSEMBLY_SCHEMA_VERSION,
        "scene": scene_name or odir.name,
        "coordinate_system": dict(GLTF_COORDINATE_SYSTEM),
        "part_frame": part_frame,
        "base": {
            "file": "base.glb",
            "skinned": bool(base_skinned),
            "joints": int(len(eff_skel.names)) if eff_skel is not None else 0,
            "animations": [a.name for a in eff_anims] if eff_skel is not None else [],
            "bounds_world": base_bounds,
        },
        "layer_edges": [[str(o), str(i)] for o, i in layer_edges],
        "parts": part_entries,
    }

    manifest_path = odir / manifest_filename
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "manifest_path": manifest_path,
        "base_glb": base_out,
        "parts_dir": parts_dir,
        "part_files": part_files,
        "manifest": manifest,
    }


def reconstruct_part_world_mesh(part_mesh: Mesh, part_entry: Mapping[str, Any]) -> Mesh:
    """Place a loaded separated part mesh into solver world space using its manifest entry."""
    if "matrix_4x4" in part_entry and part_entry["matrix_4x4"] is not None:
        mat_gltf = np.asarray(part_entry["matrix_4x4"], dtype=np.float64).reshape(4, 4)
    else:
        mat_gltf = trs(
            part_entry.get("position", [0.0, 0.0, 0.0]),
            part_entry.get("rotation_quat_xyzw", [0.0, 0.0, 0.0, 1.0]),
            part_entry.get("scale", [1.0, 1.0, 1.0]),
        )

    mat_sol = GLTF_TO_SOLVER @ mat_gltf @ SOLVER_TO_GLTF
    placed = part_mesh if np.allclose(mat_sol, np.eye(4), atol=1e-12) else transform_mesh(part_mesh, mat_sol)
    name = str(part_entry.get("name") or placed.name)
    return replace(placed, name=name)


def load_separated_assembly(manifest_path: str | Path) -> tuple[Asset, dict[str, Any]]:
    """Load a separated ``assembly.json`` + GLB directory back into one world-space ``Asset``."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"Assembly manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or "parts" not in manifest or "base" not in manifest:
        raise ValueError(f"Invalid assembly manifest: {mpath}")

    schema = str(manifest.get("schema_version", ""))
    if not schema.startswith("1."):
        raise ValueError(f"Unsupported assembly manifest schema_version: {schema!r}")

    coord = manifest.get("coordinate_system") or {}
    if coord and (
        coord.get("handedness") != "right"
        or coord.get("up_axis") != "+Y"
        or coord.get("forward_axis") != "+Z"
        or coord.get("matrix_order", "row_major") != "row_major"
    ):
        raise ValueError(f"Unsupported coordinate_system in manifest: {coord}")

    root = mpath.parent
    codec = GltfCodec()
    base_file = root / manifest["base"]["file"]
    if not base_file.is_file():
        raise FileNotFoundError(f"Base GLB referenced by manifest not found: {base_file}")
    base_asset = codec.read(base_file)

    world_parts: list[Mesh] = []
    for entry in manifest["parts"]:
        part_file = root / entry["file"]
        if not part_file.is_file():
            raise FileNotFoundError(f"Part GLB referenced by manifest not found: {part_file}")
        pa = codec.read(part_file)
        part_mesh = (
            join_meshes(pa.meshes, entry["name"])
            if len(pa.meshes) > 1
            else replace(pa.meshes[0], name=entry["name"])
        )
        world_parts.append(reconstruct_part_world_mesh(part_mesh, entry))

    combined = Asset(
        meshes=(*base_asset.meshes, *world_parts),
        skeleton=base_asset.skeleton,
        animations=base_asset.animations,
        culled=base_asset.culled,
        base_mesh_count=len(base_asset.meshes),
    )
    return combined, manifest
