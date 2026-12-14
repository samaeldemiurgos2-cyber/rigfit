# partfit-comfyui

ComfyUI custom node pack for **PartFit** — assemble 3D parts from **Tripo3D**, **Hunyuan3D**, and **Meshy** onto any base mesh guided by turnaround concept art directly inside ComfyUI.

## Installation

### 1. Clone into ComfyUI `custom_nodes`

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/weilueluo/partfit.git
# Copy or symlink bridges/partfit-comfyui into ComfyUI/custom_nodes/partfit-comfyui
```

### 2. Install Python dependencies (into ComfyUI's Python environment)

```bash
pip install -e "ComfyUI/custom_nodes/partfit[gpu]"
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

Set `GEMINI_API_KEY` (strongly recommended) and `FAL_KEY` (recommended) in your environment (it also runs [without them](../../docs/quickstart.md#with-and-without-gemini), less reliably), then restart ComfyUI — nodes appear under **`PartFit`**.

## Nodes

### `PartFit: Concept-Guided 3D Assembly` (`PartFitAssemble`)
Places unplaced 3D part meshes onto a base mesh and reshapes them, guided by 1–4 orthographic concept turnaround `IMAGE` inputs.
- **Required inputs:** `front_image` (`IMAGE`), `base_mesh_path` (`STRING`), `parts_dir_or_paths` (`STRING`, folder or newline-separated paths; one object per file, each placed once)
- **Optional inputs:** `left_image`, `back_image`, `right_image` (`IMAGE`), `output_dir` (`STRING`), `output_mode` (`assembled`/`parts`/`both`), `part_frame` (`local`/`world`), `contact` (`BOOLEAN`, default off: fewer mesh crossings, a looser match to the views), `device` (`cuda`/`cpu`), `deform` (`FLOAT`, `0`–`4`, default `1`: how freely the parts may bend), `affine` (`BOOLEAN`, default on: whether their proportions may change), `warp` (`model`/`image`/`none`: what gives way where the views show the base with other proportions), `gemini_model` (`STRING`, empty for the default, `none` to do without)
- **Outputs:** `glb_path` (`STRING` — assembled `.glb`, or `assembly.json` when `output_mode="parts"`), `preview_image` (`IMAGE`), `metrics_json` (`STRING`)

### `PartFit: Scan Generated Parts Folder` (`PartFitScanMeshFolder`)
Scans a Tripo3D / Hunyuan3D / Meshy output directory for `base.glb` and part meshes (`*.glb` / `*.obj`, including `parts_raw/` or `parts/` subdirectories).
- **Inputs:** `folder_path` (`STRING`), optional `base_filename` (`STRING`, default `base.glb`)
- **Outputs:** `base_mesh_path` (`STRING`), `part_paths` (`STRING`), `part_count` (`INT`)

## Example Workflow

Load [`examples/partfit_tripo_workflow.json`](examples/partfit_tripo_workflow.json) in ComfyUI to connect turnaround `LoadImage` nodes and a scanned Tripo3D / Hunyuan3D mesh folder into `PartFitAssemble` and `PreviewImage`.

## License

Apache-2.0 — see [`LICENSE`](LICENSE). Note that GPU differentiable rendering uses NVIDIA's `nvdiffrast`, installed separately under its non-commercial research license.
