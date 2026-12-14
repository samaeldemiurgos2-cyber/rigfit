<div align="center">

# rigfit

**Automatically assemble 3D models from images.**

[![CI](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml/badge.svg)](https://github.com/weilueluo/rigfit/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-38BDF8.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[paper coming soon]()

</div>

https://github.com/user-attachments/assets/eefd81e3-84b7-4841-ba00-e34dd623e0f0

---

## Updates

- [2026/12/14] **v0.3.0** — parts match the reference images much better (**0.56 → 0.75** overlap, mean of 11 scenes), **3× faster** (143 s → 50 s per scene), and **4** GPU dependencies instead of 10.

---

## What It Does

![Concept images plus base model and unplaced 3D parts assembled by rigfit](docs/img/pipeline_hero.jpg)

Works on characters, creatures, vehicles, and props — **no templates, no rigging rules, and no manual placement.**

---

## Comparison

![Ranger comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_ranger.jpg)

![Warhorse comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_warhorse.jpg)

![Mech comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](docs/img/compare_mech.jpg)

| Method | Ranger Match ↑ | Warhorse Match ↑ | Mech Match ↑ | Notes |
|---|---:|---:|---:|---|
| **RigFit (Ours)** | **0.85** | **0.79** | **0.78** | Parts sit where the images show them, the right way round and the right size |
| RigFit v0.2 | 0.72 | 0.41 | 0.53 | Parts too large, too small or turned round |
| Raw Placement | 0.20 | 0.12 | 0.16 | Heavy clipping and mis-scaled parts |
| Blender SW + DT | 0.32 | 0.22 | 0.11 | Shrinkwrap crushes armor and cloth into the base |
| RSWT + ARAP | 0.27 | 0.09 | 0.16 | High clipping and heavy surface distortion |

<sub>How well every part covers the pixels the images give it (IoU over all views, 1 is perfect). Mesh overlaps and all eleven scenes are in [docs/benchmarks.md](docs/benchmarks.md).</sub>

---

## How It Works

```text
  Turnaround Views ──▶ [1] Ortho Camera Calibration
                             │
                             ▼
  Unplaced Parts   ──▶ [2] Parts in the Views (Gemini boxes + SAM masks)
                             │
                             ▼
                       [3] Pose Search (576 rotations) + Differentiable Refinement (nvdiffrast)
                             │
                             ▼
                       [4] Joint Reshaping to the Views (affine + B-spline lattice)
                             │
                             ▼
                       [5] Layer Ordering & Export ──▶ GLB
```

1. **Camera Calibration** — Fits orthographic turnaround cameras (`front`, `left`, `back`, `right`) to the base mesh via differentiable silhouette, color and edge alignment (`nvdiffrast`), and stretches the base along its axes when the views show other proportions (`--warp`).
2. **Parts in the Views** — One Gemini call boxes each part in every view; SAM 3.1 (hosted) or SAM 2.1 (local) turns the boxes into masks. Pixels claimed twice go to the part they look most like (DINOv2). Without a Gemini key, SAM 2.1 cuts the views into pieces, which are matched to the parts by DINOv2 and color, and once more when the parts are placed.
3. **Pose Search & Refinement** — Renders each part in 576 evenly spread rotations, refines the best by gradient descent through `nvdiffrast`, and picks the one that both covers the part's pixels and looks like them (DINOv2). The winner is then turned all the way round its own axes and compared again, so that parts face the right way.
4. **Joint Reshaping** — Moves, turns, sizes and gently bends all parts together until the rendered scene shows what the views show. `--affine` and `--deform` set, per part, whether proportions may change and how far it may bend; with both at 0 a part keeps its exact shape.
5. **Layer Ordering & Export** — Puts stacked layers in the order the views show, and exports a modular `.glb` preserving the original skeleton and IBMs. `--contact` also resolves remaining mesh crossings.

See [docs/architecture.md](docs/architecture.md) for layer boundaries and module details.

---

## Quickstart

### Install

```bash
git clone https://github.com/weilueluo/rigfit.git
cd rigfit
pip install -e ".[gpu]"
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
export GEMINI_API_KEY="your-key"  # optional, strongly recommended: finds the parts in the views
export FAL_KEY="your-key"         # optional, recommended: SAM 3.1 masks instead of SAM 2.1 on your GPU
```

**It runs without any key, but a Gemini key is strongly recommended** (one call per scene, about 3 cents). Without one, RigFit says so and finds the parts on your GPU: free and private, but parts are missed more often, and of two that mirror one another, such as boots, both may land on the same side.

| Gemini | SAM | Match ↑ |
|---|---|---:|
| **yes** | **3.1 (`FAL_KEY`)** | **0.75** |
| yes | 2.1 (local) | 0.73 |
| no | 2.1 (local) | 0.57 |

<sub>How well the parts of the finished models cover the pixels the images give them, as above; mean of 11 scenes.</sub>

`--gemini-model` chooses the model; [the quickstart ranks them](docs/quickstart.md#gemini-models).

### Run

Prepare a folder with orthographic turnaround views (`front`, `left`, `back`, `right`) and one object per `.glb`. Each is placed once, so two boots are two files:

```text
my_scene/
├── meta.json        # {"up_axis": "+Y", "forward_axis": "+Z"}
├── base.glb         # base 3D model (rigged or static)
├── views/           # front.png, left.png, back.png, right.png
└── parts_raw/       # hat.glb, cloak.glb, armor.glb, ...
```

Run from the CLI:

```bash
# Single merged GLB (default)
rigfit assemble my_scene --out output_dir
rigfit inspect output_dir/my_scene/my_scene_assembled.glb

# Separated fitted part GLBs + assembly.json placement manifest
rigfit assemble my_scene --out output_dir --output-mode parts
rigfit inspect output_dir/my_scene/assembly.json

# Let the cape bend more, and keep the sword's exact shape (default: every part may bend a little)
rigfit assemble my_scene --out output_dir --deform cape=3 sword=0 --affine sword=0
```

Or from Python:

```python
from rigfit import assemble_scene

report = assemble_scene("my_scene", "output_dir", output_mode="both")
print(report["glb"], report["assembly_manifest"])
```

---

## Demos & Integrations

Watch `rigfit` assemble a character, a vehicle, and an armored creature live side-by-side:

https://github.com/user-attachments/assets/72e9bedb-f522-4503-81c0-85163b269047

- **Google Colab** — [Run `demos/colab_rigfit.ipynb`](https://colab.research.google.com/github/weilueluo/rigfit/blob/main/demos/colab_rigfit.ipynb) (T4 / L4 / A100 GPU)
- **Hugging Face Space** — [`demos/hf_space/`](demos/hf_space/README.md) (Gradio app with interactive 3D viewer)
- **Blender 4.2+ Extension** — [`bridges/rigfit-blender/`](bridges/rigfit-blender/README.md) (3D Viewport panel via isolated subprocess; separate GPL-3.0-or-later package)
- **ComfyUI Nodes** — [`bridges/rigfit-comfyui/`](bridges/rigfit-comfyui/README.md) (`RigFitAssemble`, `RigFitScanMeshFolder` + Tripo/Hunyuan3D workflow)
- **Unreal Editor** — [`bridges/rigfit-unreal/`](bridges/rigfit-unreal/README.md) (Interchange glTF import helper)

---

## Documentation

- [Quickstart](docs/quickstart.md) — setup, scene folder format, CLI options, and Python API
- [Architecture](docs/architecture.md) — pipeline design and module boundaries
- [Benchmarks](docs/benchmarks.md) — eleven scenes, other methods, speed, and mesh overlaps

## License

`rigfit`, `bridges/rigfit-comfyui`, `bridges/rigfit-unreal`, and `demos/` are licensed under [Apache-2.0](LICENSE).
- GPU rasterization uses NVIDIA [`nvdiffrast`](https://github.com/NVlabs/nvdiffrast), installed separately under its non-commercial research license.
- The optional Blender extension (`bridges/rigfit-blender`) is licensed separately under GPL-3.0-or-later and communicates strictly over subprocess and GLB files.
