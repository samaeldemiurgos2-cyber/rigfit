# PartFit for Blender

1-click installable **Blender 4.2+ Extension** (also compatible with **Blender 3.6–4.1 Add-ons**) for concept-guided multi-part 3D assembly using [PartFit](https://github.com/weilueluo/partfit).

## 3-Step Install & Usage

### 1. Build the installable zip

```console
python bridges/partfit-blender/build_addon_zip.py
```

This creates and validates `bridges/partfit-blender/dist/partfit_blender_addon.zip`.

### 2. Install in Blender & configure Python

- **Blender 4.2+:** Open **Edit → Preferences → Get Extensions**, click the top-right **⌄** menu → **Install from Disk…**, and pick `partfit_blender_addon.zip`.
- **Blender 3.6–4.1:** Open **Edit → Preferences → Add-ons → Install…**, pick `partfit_blender_addon.zip`, and enable **Object: PartFit**.
- Expand the **PartFit** extension/add-on preferences, set **Python Executable** to the Python interpreter (or virtualenv folder) where `partfit[gpu]` + `nvdiffrast` is installed, and click **Verify PartFit Environment**.

### 3. Assemble in the 3D Viewport

1. Open the 3D Viewport sidebar (`N`) → **PartFit** tab.
2. Pick a **Base** object (Mesh or Armature) and a **Parts** collection (or select part meshes directly in the viewport).
3. Point **Concept Views** to a folder containing turnaround PNGs (`front.png`, `left.png`, `back.png`, `right.png`), choose **Output** (`Assembled GLB`, `Separated Parts`, or `Both`), and click **Assemble**. One mesh object is one part and is placed once: two boots are two objects.

**Deform** (default `1`, `0`–`4`) says how freely parts may bend to match the views, **Resolve Contacts** also runs the contact stage, and **Settings File** takes a [YAML or JSON file](../../docs/quickstart.md#settings-in-a-file) with every other setting, also for single parts. For the best results Blender must see `GEMINI_API_KEY` (strongly recommended) and `FAL_KEY` (recommended) in its environment; it also runs [without them](../../docs/quickstart.md#with-and-without-gemini).

The add-on exports GLBs, runs `partfit assemble` in an isolated subprocess, imports either the assembled GLB or the separated `assembly.json` (placing each part GLB at its exact `SE(3)` transform with `partfit_*` custom properties) into the **`PartFit_Output`** collection, and shows the timing in the panel.

## Headless CLI Bridge

For scripted headless GLB or `assembly.json` import/export (`blender -b scene.blend --python bridges/partfit-blender/partfit_blender/bridge.py -- import-assembly out/assembly.json`), the standalone `partfit_blender` helper module remains available.

## License Isolation

This Blender bridge (`bridges/partfit-blender/`) is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE) and [COPYING](COPYING)). It communicates with `partfit` (Apache-2.0) strictly through GLB files and subprocess execution — `partfit` never imports `bpy`.
