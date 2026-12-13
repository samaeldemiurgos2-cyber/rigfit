# Quickstart

Assemble unplaced 3D part meshes (from Tripo3D, Hunyuan3D, Meshy, or artist exports) onto any bare 3D base mesh guided by turnaround concept images.

## 1. Requirements

- **Python 3.11+**
- **NVIDIA CUDA GPU** (8+ GB VRAM recommended) for Stages 1–5
- **`GEMINI_API_KEY`** (optional, strongly recommended): Gemini finds the parts in the views, in one call per scene, for about 3 cents. A key of Vercel's AI Gateway (`AI_GATEWAY_API_KEY`) or of OpenRouter (`OPENROUTER_API_KEY`) does as well; if several are set, Google's own is used, then OpenRouter's. Without any they are found by what they look like, on your GPU: free, and no picture leaves your machine, but 3 of 42 parts were not found at all ([comparison](#gemini-models))
- **`FAL_KEY`** (optional, recommended) for hosted SAM 3.1 masks, about one cent per part and view. Without it SAM 2.1 runs on your GPU. It is used together with Gemini only
- A key that is set is used: if its service fails, the run stops and says why
- **Internet on the first run**, to download the DINOv2 weights (about 350 MB) and, unless both keys are set, the SAM 2.1 weights (about 900 MB), cached by Hugging Face Hub afterwards

> **Lightweight CPU install:** `pip install -e .` installs the pure-Python GLB/OBJ codecs and `rigfit inspect` without pulling PyTorch or CUDA dependencies.

## 2. Install

```bash
git clone https://github.com/weilueluo/rigfit.git
cd rigfit

# Install RigFit with GPU pipeline dependencies (PyTorch, DINOv2, SAM 2.1, Warp)
pip install -e ".[gpu]"

# Install NVIDIA nvdiffrast (separate non-commercial research license)
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

## 3. Prepare a Scene Directory

Create a folder containing your base mesh, unplaced parts, turnaround concept views, and coordinate-axis metadata:

```text
my_character/
├── meta.json
├── base.glb
├── views/
│   ├── front.png
│   ├── left.png
│   ├── back.png
│   └── right.png
└── parts_raw/
    ├── hat.glb
    ├── cloak.glb
    └── boots.glb
```

`meta.json` specifies the base mesh's up and forward axes (glTF default is `+Y` up, `+Z` forward):

```json
{
  "up_axis": "+Y",
  "forward_axis": "+Z"
}
```

- **Views:** Provide canonical orthographic turnaround PNGs (`front`, `left`, `back`, `right`). At least `front.png` is required; all 4 views give the highest 3D accuracy.
- **Parts:** Place one `.glb` per part in `parts_raw/`. Bilateral mirror pairs (e.g., left and right boots or shoulder guards) can be supplied either as a single mesh or as a symmetric pair — Stage 2 automatically detects bilateral pairs from the concept views.

## 4. Run via CLI

```bash
export GEMINI_API_KEY="your-key"

# Assemble one or more scenes (default: single merged GLB)
rigfit assemble my_character --out rigfit_out

# Export separated fitted part GLBs + assembly.json placement manifest
rigfit assemble my_character --out rigfit_out --output-mode parts

# Export both the merged GLB and separated parts (optionally in baked world space)
rigfit assemble my_character --out rigfit_out --output-mode both --part-frame local

# Optional: run Stage 6 VLM visual critic after assembly
rigfit assemble my_character --out rigfit_out --critic

# Optional: let all parts deform further to match the views (default 1; see below)
rigfit assemble my_character --out rigfit_out --deform 2

# Optional: set single parts (file names in parts_raw/, without .glb): the cape deforms more, the belt never, the sword keeps its exact shape
rigfit assemble my_character --out rigfit_out --deform cape=3 belt=0 sword=0 --affine sword=0

# Optional: also run the Stage 5 contact stage (fewer mesh crossings, a looser match to the views)
rigfit assemble my_character --out rigfit_out --contact

# Optional: if the views show the base with other proportions than its model, change the views instead of the model ("none": neither)
rigfit assemble my_character --out rigfit_out --warp image

# Optional: another Gemini model (see below), or none at all
rigfit assemble my_character --out rigfit_out --gemini-model gemini-4-neon
rigfit assemble my_character --out rigfit_out --gemini-model none

# Optional: take the settings from a file (see below)
rigfit assemble my_character --out rigfit_out --config my_character.yaml

# Inspect any GLB/OBJ mesh or a RigFit assembly.json manifest
rigfit inspect rigfit_out/my_character/my_character_assembled.glb
rigfit inspect rigfit_out/my_character/assembly.json
```

### Settings in a file

On the command line settings are grouped by what they do; in a YAML (or JSON) file they are grouped by part:

```yaml
warp: model              # what gives way where the views show other proportions: model, image, none
contact: false
gemini_model: null       # gemini-3.8-flash if there is a key for Gemini, else none; or a model's name; or none
output_mode: assembled   # assembled, parts, both
part_frame: local        # local, world
parts:
  cloak: {affine: true, deform: 3}
  hat: {affine: false, deform: 0}
```

What the file leaves out keeps its default, and what is given on the command line comes before the file. Every run writes the settings it used, for every part, to `config.yaml` in its output folder: change that one and pass it back with `--config`.

### Gemini models

Any Gemini model that takes pictures can be named with `--gemini-model`. These were tried (December 2026, one answer per scene):

| Rank | Model | Box match |
|---|---|---|
| 1 | `gemini-4-neon` | 0.89 |
| 2 | `gemini-4-carbon` | 0.88 |
| 3 | `gemini-3.8-flash` (default) | 0.88 |
| 4 | `gemini-3.1-pro-preview` | 0.86 |
| 5 | `gemini-4-hydrogen` | 0.84 |

Box match: how well its boxes overlap the true extent of the parts (IoU, mean over the ten scenes all of them answered). The first three are close enough that their order may change from run to run; `gemini-3.8-flash` was the cheapest of the five.

What the masks made from it are worth, compared with our best ones (IoU per part, mean over eleven scenes with 42 parts; the SAM 3.1 row was measured with `gemini-4-neon`):

| | Match | Parts not found |
|---|---|---|
| Gemini and SAM 3.1 | 0.92 | 0 |
| Gemini and SAM 2.1 | 0.84 | 0 |
| `--gemini-model none` | 0.70 | 3 |

In the finished models the difference is larger: the parts cover 0.58 of the right pixels without Gemini, 0.75 with it and SAM 3.1. Without Gemini four of the eleven scenes were about as good as with it. It fails where a part looks like what it covers, such as face armour on a horse.

### Outputs

Each scene writes to `<out>/<scene_name>/`:

| File | Description |
|---|---|
| `<scene_name>_assembled.glb` | Final modular GLB with base mesh (original skeleton preserved) + all fitted parts (`--output-mode assembled\|both`) |
| `base.glb` | Original base mesh copied verbatim with skeleton & animations intact (`--output-mode parts\|both`) |
| `parts/<name>.glb` | One fitted GLB per part (including `<name>_mirror.glb` twins) with scale, handedness, and Stage 5 contact deformation baked in |
| `assembly.json` | glTF 2.0 (`+Y` up, `+Z` forward, right-handed, metres) placement manifest with exact proper `SE(3)` transforms (`position`, `rotation_quat_xyzw`, `scale`, `matrix_4x4`), bounds, layer order, and kinematic metadata |
| `stage5_final.png` | 4-view turnaround proof render comparing concept vs. assembled 3D result |
| `report.json` | Stage timings, exact before/after triangle crossings, layer DAG, output paths, and optional critic scores |

#### Separated Part Frame (`--part-frame`)

- **`local` (default):** Each `parts/<name>.glb` is centered at `(0, 0, 0)` in its local rigid frame; `assembly.json` stores the exact proper `SE(3)` transform (`scale = [1, 1, 1]`, `det(R) = +1`) to place it onto `base.glb`.
- **`world`:** Each `parts/<name>.glb` stores final base-aligned world vertices directly; `assembly.json` records identity placement transforms alongside `world_pivot` and `world_orientation_quat_xyzw`.

#### What May Happen to a Part's Shape (`--affine`, `--deform`)

Every part is moved, turned and sized evenly (a similarity transform, `Sim(3)`) to match the concept views. Two more things may happen to it, and each can be set for all parts or for single ones:

- **`--affine 0|1` (default `1`):** one matrix for the whole part, so that its proportions may change: longer, wider, flatter.
- **`--deform X` (default `1`, from `0` to `4`):** a smooth free-form deformation on top, which differs from place to place: bending, bulging, tapering. The default allows a small amount, enough to put right what an affine map cannot. `X` divides what it costs; `0` is never.

| | proportions change | deforms |
|---|---|---|
| default | yes | a little |
| `--deform cape=3` | yes | more |
| `--deform belt=0` | yes | never |
| `--affine sash=0` | no | a little |
| `--affine sword=0 --deform sword=0` | no | never: it keeps its exact shape |

Name a part by its file name in `parts_raw/` without the extension; a mirrored pair is named once. `--deform 2 belt=0` sets all parts and one exception. With several scenes in one call, each scene uses the names it has. `report.json` records every part's values. `--flex` is the old name of `--deform`.

With `--contact`, `--deform` also sets how far Stage 5 may move a part's surface to resolve intersections: at `1` each vertex may move up to 3.8% of the base model's bounding-box diagonal (less on stiff shells). Raise it to `1.5`–`2` if an inner layer still pokes through an outer one; much higher values let shells crease visibly.

## 5. Run from Python

```python
from rigfit import assemble_scene, load_separated_assembly

report = assemble_scene(
    scene_dir="my_character",
    out_dir="rigfit_out/my_character",
    output_mode="both",   # "assembled" | "parts" | "both"
    part_frame="local",   # "local" | "world"
    affine=True,          # may proportions change: one value for all parts, or {"sword": False}
    deform=1.0,           # how freely parts deform beyond that, 0-4: one value for all, or {"cape": 3, "sword": 0}
    contact=False,        # also run the Stage 5 contact stage
    run_critic=False,
    device="cuda",
)
print("GLB:", report["glb"])
print("Manifest:", report["assembly_manifest"])
print("Crossings:", report["crossings_before"], "->", report["crossings_after"])  # counted by the contact stage; -1 without it

# Reconstruct a separated export back into one world-space Asset (CPU-only)
asset, manifest = load_separated_assembly(report["assembly_manifest"])
```

To process a batch of scenes while reusing the DINOv2 model and `nvdiffrast` context across runs:

```python
from rigfit import NvDiffRenderer, TorchDinoExtractor, assemble_scene

extractor = TorchDinoExtractor(device="cuda")
renderer = NvDiffRenderer(device="cuda")

for scene in ["scene_a", "scene_b"]:
    assemble_scene(scene, f"rigfit_out/{scene}", extractor=extractor, ren=renderer)
```

## 6. Editor & Workflow Integrations

- **Blender 4.2+:** Install the add-on from [`bridges/rigfit-blender/`](../bridges/rigfit-blender/README.md) to pick base/parts from the 3D Viewport and re-import the assembled GLB in one click.
- **ComfyUI:** Load [`bridges/rigfit-comfyui/`](../bridges/rigfit-comfyui/README.md) to chain Tripo3D / Hunyuan3D / Meshy generation directly into `RigFitAssemble`.
- **Unreal Engine:** Import the output `.glb` with [`bridges/rigfit-unreal/`](../bridges/rigfit-unreal/README.md).
