# Architecture

`rigfit` is organized into four clean layers with strict import boundaries verified in CI by `import-linter`:

```text
src/rigfit/
├── core/        # Pure NumPy/SciPy mesh types, exact predicates, transforms, topology
├── codecs/      # Pure-Python glTF 2.0 / GLB (skinned + PBR) and OBJ/STL codecs
├── pipeline/    # 5-stage concept-guided neural assembly & contact fitting engine
└── cli.py       # Unified CLI: `rigfit assemble` and `rigfit inspect`
```

## Layer Boundaries

Three `import-linter` contracts in `.importlinter` enforce clean separation:

| Layer | Allowed | Forbidden |
|---|---|---|
| `rigfit.core` | Standard library, NumPy, SciPy | `codecs`, `pipeline`, `cli`, `torch`, `cv2`, `warp`, `nvdiffrast`, `bpy`, `unreal`, `bridges` |
| `rigfit.codecs` | `rigfit.core`, `pygltflib`, `trimesh`, `Pillow` | `pipeline`, `cli`, `torch`, `cv2`, `warp`, `nvdiffrast`, `bpy`, `unreal`, `bridges` |
| `rigfit` (wheel) | Declared Python + optional `[gpu]` deps | `bridges`, `bpy`, `unreal`, `igl`, `pymeshfix`, `ultralytics` |

Because `rigfit.__init__` lazily imports the GPU pipeline only when `assemble_scene`, `TorchDinoExtractor`, or `NvDiffRenderer` is accessed, importing `rigfit` or running `rigfit inspect` works on lightweight CPU-only environments without PyTorch or CUDA.

## The 5-Stage Neural Assembly Pipeline

### Stage 1 — Camera Calibration & Diffeomorphic Base Warp (`calibrate.py`)
Fits orthographic turnaround cameras (`front`, `left`, `back`, `right`) to the bare 3D base mesh via differentiable silhouette alignment (`nvdiffrast`). When concept art proportions differ slightly from the bare base mesh, a regularized 3D B-spline displacement field softly aligns the base silhouette to the concept before part grounding.

### Stage 2 — Multi-View 3D Grounding & Geometry Classification (`grounding.py`, `sam2_local.py`)
Segments each part across concept views (VLM semantic grounding + local SAM 2 mask refinement), enforces 3D visual-hull consistency across views, extracts front-to-back layer ordering edges and bilateral mirror pairs, and classifies each part purely from 3D/2D geometry:
- **Geometry class:** `rigid` vs. `draped_shell` (hollow open shells that wrap around the base).
- **Attachment topology:** `detached_floating`, `socket_cantilever`, `surface_contact`, or `enclosing_wrap`.

### Stage 2b — Cameras Aimed at the Base (`reshape.py`)
Moves each concept view's camera, and brings all of them to one size, to where the bare base covers the pixels the view's label map gives the base and none of the background. Where a view shows a part the base cannot be seen, so those pixels do not count. The later stages read the parts' pixels through these cameras.

### Stage 3 — Dense DINOv2 Correspondences & Ortho PnP (`dino.py`, `pnp_init.py`)
Renders each unplaced 3D part from a uniform multi-view spherical grid, extracts dense DINOv2 patch descriptors, matches them against the grounded concept regions, and solves closed-form orthographic PnP + RANSAC to recover global 3D orientation (`SO(3)`) and scale without getting trapped in local rotational minima.

### Stage 4 — Joint Typed Pose Optimization (`solve_pose.py`, `kinematics.py`)
Jointly refines all part transforms via differentiable silhouette, depth, and layer-order rendering under an Augmented Lagrangian objective:
- Strict similarity (`Sim(3)`) on rigid and bilaterally mirrored parts (shared reflected transforms).
- Bounded anisotropic scaling on hollow draped shells.
- Deterministic Quality Gate checking tube-limb alignment and silhouette IoU, with automatic exclusion re-seeding and best-iterate rollback.
- **Choice between candidates (`features.py`):** Outlines tell where a part is and how large, not which way round: a part turned half round covers the same pixels. So each fitted candidate is tried all four ways round where it stands: as fitted, and turned half round about each of the part's own axes through the middle of its box. Each is rendered in full detail over the base and compared with the concept views where they show the part, by the cosine between DINOv2 patch features, where every patch of the view counts with the most similar of the rendered patches at and around its place. The one taken has the highest product of that and of the overlap of its outline with the part's pixels.

### Stage 4b — Reshape to the Concept Views (`reshape.py`)
Moves, turns, grows and bends the posed parts until the scene, rendered through the calibrated cameras, shows what the concept views' label maps show. All parts are solved at once by gradient descent on antialiased label renders:
- **Every part:** Bends through one cubic B-spline lattice per part and stays outside the base. Staying outside only bends a part: where it is, how it is turned and how large it is, the concept views alone decide.
- **Parts named with `--rigid`:** Keep their shape: they are only moved, turned and sized as a whole, and may be mounted into the base.
- **Price of strain (`--flex`):** Stretching, shearing and bending cost in proportion to the squared strain; `--flex` divides the price.

### Stage 4c — The Other Way Round (`reshape.py`)
Some parts look nearly the same two ways round until everything else is in place. So every part is put the next best way round that the pose solve found, the scene is reshaped once more, and the way stays whose finished scene looks more like the concept views where they show the part (the same comparison of DINOv2 patch features). Outlines do not count here: reshaping bends either way to the same one.

### Stage 5 — Rigid-Preserving Contact Fitting & Export (`deform.py`, `export.py`, `vol_cage.py`, `warp_bvh.py`, `crossings.py`)
The contact fitting runs only with `--contact`, between Stage 4c and Stage 5b. It resolves mesh-to-mesh intersections without crushing hard-surface geometry:
- **Parts named with `--rigid`:** Preserves exact rigid shape via symmetric `Sim(3)` micro-clearance against Warp GPU BVH signed distances.
- **All other parts:** Adapts only colliding regions via a rest-anchored volumetric B-spline cage (`vol_cage.py`) followed by localized C++ `ipctk` exact edge/triangle crossing polish (`crossings.py`).
- **Deformation budget (`flex.py`, `--flex`, default 1.0, range 0.25–4):** Scales the shells' per-vertex displacement cap (3.8% of the base bounding-box diagonal at 1.0, down to 1.6% on stiff shells) and cage drift limit, and divides the rest-anchor weight by the same factor. Rigid parts are unaffected.
- **Export (`export.py`, pure-Python CPU-safe):** Denormalizes every fitted part back to world space and writes either a single Khronos-validated modular `.glb` (`--output-mode assembled`), separated `base.glb` + `parts/<name>.glb` files with a glTF 2.0 `SE(3)` placement manifest `assembly.json` (`--output-mode parts`, supporting `--part-frame local|world`), or both (`--output-mode both`), preserving the original base skeleton, inverse-bind matrices, animations, and PBR materials.

### Stage 5b — Layer Order (`reshape.py`)
Puts stacked layers in the order the concept views show. Along every camera ray, the surfaces lying on the part a view shows there, or with it on the ground (the base and the parts named with `--rigid`), are sorted a small margin apart, and the part shown comes to the front. Rigid parts do not move. The others stay out of the ground, except under a rigid part that a view shows lying on the ground closer than that margin: there they go under the rigid part.

### Optional Stage 6 — VLM Visual Critic (`critic.py`)
Enabled with `--critic`: renders the assembled turnaround and inspects per-part chirality and orientation, triggering targeted re-solve passes only when a repair strictly improves the critique score.

## Host Bridges

Editor integrations live outside `src/rigfit/` under `bridges/` and communicate strictly via GLB files or subprocess calls:
- `bridges/rigfit-blender/` — GPL-3.0-or-later Blender 4.2+ extension calling `python -m rigfit.cli assemble` in an isolated subprocess.
- `bridges/rigfit-comfyui/` — Apache-2.0 ComfyUI custom nodes (`RigFitAssemble`, `RigFitScanMeshFolder`).
- `bridges/rigfit-unreal/` — Apache-2.0 Unreal Editor Interchange glTF import helper.
