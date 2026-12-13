# Quickstart

Assemble unplaced 3D part meshes (from Tripo3D, Hunyuan3D, Meshy, or artist exports) onto any bare 3D base mesh guided by turnaround concept images.

## 1. Requirements

- **Python 3.11+**
- **NVIDIA CUDA GPU** (8+ GB VRAM recommended) for Stages 1–5
- **`GEMINI_API_KEY`** environment variable for Stage 2 semantic multi-view grounding (and optional `--critic` Stage 6 check)
- **Internet on the first run**, to download the DINOv2 weights (about 350 MB, cached by Hugging Face Hub afterwards)

> **Lightweight CPU install:** `pip install -e .` installs the pure-Python GLB/OBJ codecs and `rigfit inspect` without pulling PyTorch or CUDA dependencies.

## 2. Install

```bash
git clone https://github.com/weilueluo/rigfit.git
cd rigfit

# Install RigFit with GPU pipeline dependencies (PyTorch, DINOv2, SAM 2, Warp, ipctk)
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

# Optional: let the parts be reshaped further to match the views (default 1.0; see below)
rigfit assemble my_character --out rigfit_out --flex 2

# Optional: set single parts (file names in parts_raw/, without .glb): the cape bends more, the belt never bends, the sash keeps its proportions
rigfit assemble my_character --out rigfit_out --part-flex cape=3 belt=0 --no-stretch sash

# Optional: also run the Stage 5 contact stage (fewer mesh crossings, a looser match to the views)
rigfit assemble my_character --out rigfit_out --contact

# Inspect any GLB/OBJ mesh or a RigFit assembly.json manifest
rigfit inspect rigfit_out/my_character/my_character_assembled.glb
rigfit inspect rigfit_out/my_character/assembly.json
```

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

#### What Each Part May Do (`--part-flex`, `--no-stretch`)

Every part is moved, turned and sized to match the concept views. Two more things may happen to its shape, and each can be set per part:

| | stretched as a whole (longer, wider, flatter) | bent |
|---|---|---|
| default | yes | yes, as `--flex` allows |
| `--part-flex cape=3` | yes | more freely than the others (`0.25`–`4`) |
| `--part-flex belt=0` | yes | never |
| `--no-stretch sash` | no | yes |
| `--part-flex sword=0 --no-stretch sword` | no | never: it keeps its exact shape |

Name a part by its file name in `parts_raw/` without the extension; a mirrored pair is named once. With several scenes in one call, each scene uses the names it has. `assembly.json` records the choice per part (`kinematic_class`, `deformed`).

#### Deformation Budget (`--flex`)

Bending has a price, in proportion to the squared strain. `--flex` divides that price. With `--contact`, Stage 5 also moves the parts that are not rigid as far as needed to resolve intersections, within a budget: by default each vertex may move up to 3.8% of the base model's bounding-box diagonal (less on stiff shells); `--flex` scales that budget, the cage drift limit, and inversely the pull back to the input shape.

- **`1.0` (default):** The default balance between fit and shape fidelity.
- **Above 1 (e.g. `2`):** Use for a closer match to the views, or with `--contact` when an inner layer still pokes through an outer one, such as a robe collar showing through a scarf. Start with `1.5`–`2`: much higher values let shells crease visibly.
- **Below 1 (down to `0.25`):** Keeps authored shapes closer to the input, at the cost of a looser match.

Accepted range: `0.25`–`4`. `--part-flex` sets it for single parts, where `0` is allowed too. `report.json` records every part's value as `flex`, and the parts that keep their proportions as `no_stretch`.

## 5. Run from Python

```python
from rigfit import assemble_scene, load_separated_assembly

report = assemble_scene(
    scene_dir="my_character",
    out_dir="rigfit_out/my_character",
    output_mode="both",   # "assembled" | "parts" | "both"
    part_frame="local",   # "local" | "world"
    flex=1.0,             # how freely parts are reshaped, 0.25-4
    part_flex={"cape": 3, "belt": 0},  # the same for single parts; 0: never bends
    no_stretch=("sash",),  # parts that keep their proportions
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
