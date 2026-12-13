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

### Stage 1 — Camera Calibration (`calibrate.py`)
Fits an orthographic camera per concept view to the bare base mesh: a coarse search over size and height, then gradient descent on silhouettes, colours and edges (`nvdiffrast`).

### Stage 2 — Multi-View Grounding (`grounding.py`, `segment.py`, `match.py`)
Asks Gemini (`--gemini-model`) for each part's boxes and points in every view, what it looks like there, how many of it there are, and which part lies over which. A model that holds both of a pair in one file is recognised by its shape, whatever the answer says. The question carries pictures of the loose parts and of the bare base, not the parts' names. SAM turns each box into a mask (`segment.py`): SAM 3.1 from a hosted provider if its key is in the environment (`FAL_KEY` or `FAL_API_KEY`), asked with the part's description and its box; otherwise SAM 2.1 on this machine, asked with the box and the points, its weights downloaded once. A key that is set is meant: if the provider fails, so does the run. A pixel that several masks claim stays open until the parts are placed: then it goes to the part Gemini says lies over the others or, where it says nothing, to the one in front there. Saved masks in the cache directory are used instead where there are any, unless another model is asked for.

Without Gemini (no key for it, or `--gemini-model none`), SAM 2.1 cuts every view into pieces, prompted by a grid of points only, and each piece goes to the 3D model, a part or the bare base, whose renderings look most like it (DINOv2 patch features and colour, `match.py`). A part seen on the left and the right but never in the middle is a pair. These pieces do not overlap, and nothing says which part lies over which.

### Stage 2b — Cameras Aimed at the Base (`reshape.py`)
Moves each concept view's camera, and brings all of them to one size, to where the bare base covers the pixels the view's label map gives the base and none of the background. Where a view shows a part the base cannot be seen, so those pixels do not count. The later stages read the parts' pixels through these cameras.

**Warp (`warp.py`, `--warp`, default `model`):** The same fit is made once more with the base free to be longer or shorter along each of its three axes. If that moves no point of it by more than 1 % of a picture, nothing is changed. Otherwise `model` gives the base those proportions, its joints and animations with it; `image` leaves the base and gives the pictures and their masks the base's proportions; `none` does not look. It is affine: the base is never bent.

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
- **Every part:** Has one cubic B-spline lattice and stays outside the base. Staying outside only changes a part's shape: where it is, how it is turned and how large it is, the concept views alone decide.
- **Affine (`--affine`, on by default):** What the lattice does is split in two. The affine part is the symmetric part of the matrix that best fits the displacement of the part's points: its proportions change the same way everywhere. Without it, Stage 4 does not size the part per axis either.
- **Deform (`--deform`, default 1, 0 to 4):** The free-form deformation that is left. Both are charged by their squared strain, at separate prices; `--deform` divides the second. A part whose deform is 0 may be mounted into the base.
- **Neither:** The part keeps its exact shape and is only moved, turned and sized as a whole.

### Stage 5 — Rigid-Preserving Contact Fitting & Export (`deform.py`, `export.py`, `vol_cage.py`, `warp_bvh.py`, `crossings.py`)
The contact fitting runs only with `--contact`, between Stage 4b and Stage 5b. It resolves mesh-to-mesh intersections without crushing hard-surface geometry:
- **Parts that never deform (`--deform PART=0`):** Preserves their shape via symmetric `Sim(3)` micro-clearance against Warp GPU BVH signed distances.
- **All other parts:** Adapts only colliding regions via a rest-anchored volumetric B-spline cage (`vol_cage.py`) followed by localized C++ `ipctk` exact edge/triangle crossing polish (`crossings.py`).
- **Deformation budget (`freedom.py`, `--deform`, default 1, 0 to 4):** Scales the shells' per-vertex displacement cap (3.8% of the base bounding-box diagonal at 1.0, down to 1.6% on stiff shells) and cage drift limit, and divides the rest-anchor weight by the same factor. Rigid parts are unaffected.
- **Export (`export.py`, pure-Python CPU-safe):** Denormalizes every fitted part back to world space and writes either a single Khronos-validated modular `.glb` (`--output-mode assembled`), separated `base.glb` + `parts/<name>.glb` files with a glTF 2.0 `SE(3)` placement manifest `assembly.json` (`--output-mode parts`, supporting `--part-frame local|world`), or both (`--output-mode both`), preserving the original base skeleton, inverse-bind matrices, animations, and PBR materials.

### Stage 5b — Layer Order (`reshape.py`)
Puts stacked layers in the order the concept views show. Along every camera ray, the surfaces lying on the part a view shows there, or with it on the ground (the base and the parts that never deform), are sorted a small margin apart, and the part shown comes to the front. Rigid parts do not move. The others stay out of the ground, except under a rigid part that a view shows lying on the ground closer than that margin: there they go under the rigid part.

### Optional Stage 6 — VLM Visual Critic (`critic.py`)
Enabled with `--critic`: renders the assembled turnaround and inspects per-part chirality and orientation, triggering targeted re-solve passes only when a repair strictly improves the critique score.

## Host Bridges

Editor integrations live outside `src/rigfit/` under `bridges/` and communicate strictly via GLB files or subprocess calls:
- `bridges/rigfit-blender/` — GPL-3.0-or-later Blender 4.2+ extension calling `python -m rigfit.cli assemble` in an isolated subprocess.
- `bridges/rigfit-comfyui/` — Apache-2.0 ComfyUI custom nodes (`RigFitAssemble`, `RigFitScanMeshFolder`).
- `bridges/rigfit-unreal/` — Apache-2.0 Unreal Editor Interchange glTF import helper.
