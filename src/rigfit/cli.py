"""Command-line interface for RigFit."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from rigfit import __version__
from rigfit.codecs import GltfCodec, StaticMeshCodec
from rigfit.config import PART, SCENE, WARPS, load_config
from rigfit.pipeline.export import VALID_OUTPUT_MODES, VALID_PART_FRAMES
from rigfit.pipeline.freedom import DEFORM_MAX, affine, deform


def _cmd_assemble(args: argparse.Namespace) -> int:
    config = load_config(args.config) if args.config else {"parts": {}}
    parts = {scene_dir: {p.stem for p in (scene_dir / "parts_raw").glob("*.glb")} for scene_dir in args.scene_dirs}
    if unknown := sorted(set(config["parts"]).difference(*parts.values())):
        raise ValueError(f"{args.config}: no part of the scenes given: {unknown}")
    for setting in PART:
        named = {name for name, _ in getattr(args, setting) if name}
        if unknown := sorted(named.difference(*parts.values())):
            raise ValueError(f"--{setting} names no part of the scenes given: {unknown}")

    def part_settings(name: str, scene_dir: Path) -> dict[str, object]:
        """Every part's value: its own on the command line, or else the one for all parts there, or else the config file's, or else the default."""
        values = dict(getattr(args, name))
        return {p: values.get(p, values.get("", config["parts"].get(p, {}).get(name, PART[name][0]))) for p in parts[scene_dir]}

    scene = {name: config.get(name, default) if getattr(args, name) is None else getattr(args, name) for name, (default, _) in SCENE.items()}

    from rigfit.pipeline.common import NvDiffRenderer
    from rigfit.pipeline.pipeline import assemble_scene

    ren = NvDiffRenderer(device=args.device)
    results = []
    for scene_dir in args.scene_dirs:
        out_dir = args.out / scene_dir.name
        results.append(
            assemble_scene(
                scene_dir,
                out_dir,
                ren=ren,
                device=args.device,
                **scene,
                **{name: part_settings(name, scene_dir) for name in PART},
            )
        )

    print("\n==================== RIGFIT SUMMARY ====================")
    for res in results:
        cross = f"cross: {res['crossings_before']:6d} -> {res['crossings_after']:5d} | " if scene["contact"] else ""
        print(f"  {res['pair']:30s} | {cross}mode: {res.get('output_mode', 'assembled'):9s} | time: {res['total_s']:5.1f}s")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.mesh)
    if not path.is_file():
        raise FileNotFoundError(f"Asset not found: {path}")
    if path.suffix.lower() == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or "parts" not in manifest or "base" not in manifest:
            raise ValueError(f"Not a RigFit assembly manifest: {path}")
        root = path.parent
        base_entry = manifest["base"]
        base_file = root / base_entry["file"]
        summary = {
            "file": str(path),
            "schema_version": manifest.get("schema_version"),
            "scene": manifest.get("scene"),
            "part_frame": manifest.get("part_frame"),
            "coordinate_system": manifest.get("coordinate_system"),
            "base": {
                "file": base_entry.get("file"),
                "exists": base_file.is_file(),
                "skinned": base_entry.get("skinned"),
                "joints": base_entry.get("joints"),
                "animations": base_entry.get("animations", []),
            },
            "parts": [
                {
                    "name": p.get("name"),
                    "file": p.get("file"),
                    "exists": (root / p["file"]).is_file(),
                    "kinematic_class": p.get("kinematic_class"),
                    "attachment_mode": p.get("attachment_mode"),
                    "deformed": p.get("deformed"),
                    "mirror_of": p.get("mirror_of"),
                    "layer_index": p.get("layer_index"),
                    "position": p.get("position"),
                    "rotation_quat_xyzw": p.get("rotation_quat_xyzw"),
                }
                for p in manifest.get("parts", [])
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    codec = GltfCodec() if path.suffix.lower() in (".glb", ".gltf") else StaticMeshCodec()
    asset = codec.read(path)
    summary = {
        "file": str(path),
        "meshes": [
            {
                "name": m.name,
                "vertices": int(len(m.vertices)),
                "faces": int(len(m.faces)),
                "skinned": m.skin is not None,
                "materials": len(m.materials),
            }
            for m in asset.meshes
        ],
        "joints": len(asset.skeleton.names) if asset.skeleton is not None else 0,
        "animations": [a.name for a in asset.animations],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _per_part_arg(setting: Callable[[str], object]) -> Callable[[str], tuple[str, object]]:
    """Parses X (for all parts, under the name "") or PART=X."""

    def parse(raw: str) -> tuple[str, object]:
        part, named, value = raw.rpartition("=")
        if named and not part:
            raise argparse.ArgumentTypeError(f"expected X or PART=X, got {raw!r}")
        try:
            return part, setting(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigfit",
        description="Concept-guided multi-part 3D assembly and contact fitting.",
    )
    parser.add_argument("--version", action="version", version=f"rigfit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_asm = sub.add_parser(
        "assemble",
        help="Assemble unplaced 3D part meshes onto a base mesh from concept turnaround views.",
    )
    p_asm.add_argument(
        "scene_dirs",
        nargs="+",
        type=Path,
        help="One or more scene directories containing meta.json, base.glb, views/, and parts_raw/.",
    )
    p_asm.add_argument(
        "--out",
        type=Path,
        default=Path("rigfit_out"),
        help="Output root directory (each scene writes to <out>/<scene_name>/).",
    )
    p_asm.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help=(
            "A YAML or JSON file with the settings below, every part's own under 'parts'. What is given on the command "
            "line comes before it. Each run writes the one it used to <out>/<scene_name>/config.yaml."
        ),
    )
    p_asm.add_argument(
        "--output-mode",
        choices=VALID_OUTPUT_MODES,
        help=(
            "Output format: 'assembled' writes one merged GLB (default), "
            "'parts' writes base.glb + parts/<name>.glb + assembly.json, "
            "'both' writes both."
        ),
    )
    p_asm.add_argument(
        "--part-frame",
        choices=VALID_PART_FRAMES,
        help=(
            "Vertex frame for separated part GLBs when --output-mode is 'parts' or 'both': "
            "'local' centers each part at its own origin and stores SE(3) placement in assembly.json (default), "
            "'world' bakes final world pose into vertices and writes identity transforms."
        ),
    )
    p_asm.add_argument(
        "--affine",
        type=_per_part_arg(affine),
        nargs="+",
        action="extend",
        default=[],
        metavar="[PART=]0|1",
        help=(
            "Whether a part's proportions may change as a whole (an affine map: longer, wider, flatter), for all parts "
            "or for single ones (e.g. --affine sword=0). Default 1. Parts are named by file name in parts_raw/ without "
            "the extension. Every part is always moved, turned and sized evenly."
        ),
    )
    p_asm.add_argument(
        "--deform",
        type=_per_part_arg(deform),
        nargs="+",
        action="extend",
        default=[],
        metavar="[PART=]X",
        help=(
            f"How freely a part may deform beyond that, differently from place to place (0-{DEFORM_MAX:g}), for all parts "
            "or for single ones (e.g. --deform 0.5 cape=3 sword=0). 0: never. Default 1, a small amount: enough to put "
            "right what an affine map cannot. With --contact it also scales how far Stage 5 may move a part's surface."
        ),
    )
    p_asm.add_argument("--flex", dest="deform", type=_per_part_arg(deform), nargs=1, action="extend", help="The old name of --deform.")
    p_asm.add_argument(
        "--warp",
        choices=WARPS,
        help=(
            "What gives way where the pictures show the base with other proportions than its model has (longer, wider, "
            "deeper): the base 'model' (default), its skeleton with it, the 'image', or 'none'. A base that fits is left alone."
        ),
    )
    p_asm.add_argument(
        "--gemini-model",
        metavar="MODEL",
        help=(
            "Which Gemini model finds the parts in the pictures (default: gemini-3.8-flash if there is a key for it, else 'none'). "
            "'none' finds them by what they look like, on this machine: free and private, but clearly worse. docs/quickstart.md ranks the models."
        ),
    )
    p_asm.add_argument(
        "--contact",
        action=argparse.BooleanOptionalAction,
        help=(
            "Also run the crossing-gated contact stage (Stage 5) after the parts are reshaped: "
            "fewer mesh crossings, a looser match to the concept views (off by default)."
        ),
    )
    p_asm.add_argument(
        "--critic",
        action="store_true",
        help="Run optional Stage 6 VLM visual critique after assembly (off by default).",
    )
    p_asm.add_argument(
        "--device",
        default="cuda",
        help="PyTorch/Warp compute device (default: cuda).",
    )
    p_asm.set_defaults(func=_cmd_assemble)

    p_ins = sub.add_parser(
        "inspect",
        help="Print mesh, material, and rig summary for a GLB/OBJ asset or a RigFit assembly.json manifest.",
    )
    p_ins.add_argument(
        "mesh",
        type=Path,
        help="Path to a .glb, .gltf, .obj, .ply, .stl, or assembly.json file.",
    )
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
