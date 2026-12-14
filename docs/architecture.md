# Architecture

`partfit` is organized into four clean layers with strict import boundaries verified in CI by `import-linter`:

```text
src/partfit/
├── core/        # Pure NumPy/SciPy mesh types, exact predicates, transforms, topology
├── codecs/      # Pure-Python glTF 2.0 / GLB (skinned + PBR) and OBJ/STL codecs
├── pipeline/    # the assembly: cameras, parts in the views, poses, shapes, layers, export
├── config.py    # settings of a run, in a YAML or JSON file
└── cli.py       # Unified CLI: `partfit assemble` and `partfit inspect`
```

## Layer Boundaries

Three `import-linter` contracts in `.importlinter` enforce clean separation:

| Layer | Allowed | Forbidden |
|---|---|---|
| `partfit.core` | Standard library, NumPy, SciPy | `codecs`, `pipeline`, `cli`, `torch`, `cv2`, `warp`, `bpy`, `unreal`, `bridges` |
| `partfit.codecs` | `partfit.core`, `pygltflib`, `trimesh`, `Pillow` | `pipeline`, `cli`, `torch`, `cv2`, `warp`, `bpy`, `unreal`, `bridges` |
| `partfit` (wheel) | Declared Python + optional `[gpu]` deps | `bridges`, `bpy`, `unreal`, `igl`, `pymeshfix`, `ultralytics` |

Because `partfit.__init__` lazily imports the GPU pipeline only when `assemble_scene` or `Renderer` is accessed, importing `partfit` or running `partfit inspect` works on lightweight CPU-only environments without PyTorch or CUDA.

## The Assembly Pipeline

Every `.glb` in `parts_raw/` is one object and is placed once. Nothing is mirrored, split or added: for two shoulder guards, give two files.

### Drawing (`raster.py`)
Every stage that fits something draws it and compares the drawing with the views, so the drawing has gradients. Two Warp kernels find which triangle each pixel shows and where outlines run; the rest is PyTorch. An outline is followed over the surface, from triangle to triangle, to where the mesh ends or turns back, so it pulls on the shape just as well when triangles are smaller than pixels. The views are orthographic, so there is no perspective; it runs on the CPU too, slowly.

### Stage 1 — Camera Calibration (`calibrate.py`)
Fits an orthographic camera per concept view to the bare base mesh: in each of 28 sizes, from a tenth of a picture's height up, the base starts where it explains the picture best of all places (tried by Fourier transform) and is fitted by gradient descent on silhouettes, colours and edges. The size is taken with which the bare base looks most like the pictures (DINOv2). The base may be a small share of the subject, and stand elsewhere in each picture.

### Stage 2 — Parts in the Views (`grounding.py`, `segment.py`, `match.py`)
Finds out which part every pixel of the views shows.

- **Where a part is:** Gemini (`--gemini-model`) is asked once per scene, with the concept views and a picture of each loose part. All it answers is a box per part and view and a few words on what the part looks like there. It is not told the parts' names, and not asked which part lies over which.
- **Its pixels:** SAM turns each box into a mask. If the key of a hosted provider is in the environment (`FAL_KEY` or `FAL_API_KEY`), SAM 3.1 is asked with the box and the words; otherwise SAM 2.1 on this machine is asked with the box, its weights downloaded once. A key that is set is meant: if the provider fails, so does the run.
- **Pixels several masks claim** go to the one of their parts they look most like: DINOv2 patch features and colour, against renderings of the parts.
- **Without Gemini** (no key for it, or `--gemini-model none`), SAM 2.1 cuts every view into pieces, prompted by a grid of points only, and each piece goes to the 3D model, a part or the bare base, whose renderings look most like it. Once the parts are posed and reshaped from that, it is done once more: now it also counts which of them the solved scene shows at a place, and the parts are posed again. Two parts that mirror one another look the same to it and can be swapped.

Saved answers and masks in the cache directory are used again, unless another model is asked for.

### Stage 2b — Cameras Aimed at the Base (`reshape.py`)
Moves each concept view's camera, and brings all of them to one size, to where the bare base covers the pixels the views give the base and none of the background. Where a view shows a part the base cannot be seen, so those pixels do not count. The later stages read the parts' pixels through these cameras.

**Warp (`warp.py`, `--warp`, default `model`):** The same fit is made once more with the base free to be longer or shorter along each of its three axes. If that moves no point of it by more than 1 % of a picture, nothing is changed. Otherwise `model` gives the base those proportions, its joints and animations with it; `image` leaves the base and gives the pictures and their masks the base's proportions; `none` does not look. It is affine: the base is never bent.

### Stages 3 and 4 — Pose of Each Part (`solve_pose.py`, `features.py`)
- **Start:** The part's pixels in all views together give the box it fills in 3D, and with it its size and place for any rotation.
- **Search:** 576 rotations, spread evenly, are rendered over the base in two sizes each and scored by outline, colour and edges. The 12 best that differ go on. Nothing is assumed about which way round a model is given, or about its symmetry.
- **Refine:** Rotation, size and place of all candidates are fitted at once by gradient descent. With `--affine` the part may also be sized along each of its axes. Reaching beyond a picture's frame costs as much as covering its background, unless the subject itself is cut off there.
- **Choose:** Outlines tell where a part is and how large, not which way round: a part turned half round covers the same pixels, and one that is round about an axis covers them turned any way about it. So each fitted candidate is rendered in full detail over the base and compared with the concept views by DINOv2 patch features; the best has the highest product of that and of the overlap of its outline with the part's pixels. A view counts by how many pixels of the part it shows, so one that barely shows it, or contradicts the others there, does not decide; one that does not show it at all still tells that it is not on the background.
- **Turn:** The best is turned all the way round each of its own axes in steps of 30°, filling the same box. Every turn is refined and compared in the same way, and the best of them all once more, turned by 7.5° and by 15° either way.

### Stage 4b — Reshape to the Concept Views (`reshape.py`)
Moves, turns, grows and bends the posed parts until the scene, rendered through the cameras, shows what the concept views show. All parts are solved at once by gradient descent on antialiased label renders.
- **Every part:** Has one cubic B-spline lattice and stays outside the base. Staying outside only changes a part's shape: where it is, how it is turned and how large it is, the concept views alone decide.
- **Affine (`--affine`, on by default):** What the lattice does is split in two. The affine part is the symmetric part of the matrix that best fits the displacement of the part's points: its proportions change the same way everywhere.
- **Deform (`--deform`, default 1, 0 to 4):** The free-form deformation that is left. Both are charged by their squared strain, at separate prices; `--deform` divides the second. A part whose deform is 0 may be mounted into the base.
- **Neither:** The part keeps its exact shape and is only moved, turned and sized as a whole.

### Stage 5 — Contacts, optional (`deform.py`, `warp_bvh.py`, `crossings.py`)
Runs only with `--contact`, between Stage 4b and Stage 5b. It resolves intersections of meshes, at the price of a looser match to the views. Parts are taken from the inside out, in the order the views show.
- **Parts that never deform (`--deform PART=0`):** are moved and sized by a few percent at most, as a whole.
- **All other parts:** Vertices inside the base or an inner part are pushed out along Warp BVH distances, smoothed over the mesh and capped (`--deform` scales the cap).
- **Gate:** A change is kept only if the exact count of crossing triangles goes down.

### Stage 5b — Layer Order (`reshape.py`)
Puts stacked layers in the order the concept views show. Along every camera ray, the surfaces lying on the part a view shows there, or with it on the ground (the base and the parts that never deform), are sorted a small margin apart, and the part shown comes to the front. Parts that never deform do not move. The others stay out of the ground, except under such a part that a view shows lying on the ground closer than that margin: there they go under it. Which part lies over which, in `assembly.json`, is read off here too.

### Export (`export.py`, CPU only)
Brings every fitted part back to world space and writes either one modular `.glb` (`--output-mode assembled`), separate `base.glb` + `parts/<name>.glb` files with a glTF 2.0 `SE(3)` placement manifest `assembly.json` (`--output-mode parts`, with `--part-frame local|world`), or both (`--output-mode both`). The base keeps its skeleton, inverse-bind matrices, animations, and PBR materials.

## Host Bridges

Editor integrations live outside `src/partfit/` under `bridges/` and communicate strictly via GLB files or subprocess calls:
- `bridges/partfit-blender/` — GPL-3.0-or-later Blender 4.2+ extension calling `python -m partfit.cli assemble` in an isolated subprocess.
- `bridges/partfit-comfyui/` — Apache-2.0 ComfyUI custom nodes (`PartFitAssemble`, `PartFitScanMeshFolder`).
- `bridges/partfit-unreal/` — Apache-2.0 Unreal Editor Interchange glTF import helper.
