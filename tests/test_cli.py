"""CLI and package-level surface tests (CPU-only, no GPU dependencies required)."""

from __future__ import annotations

import json

import pytest

from rigfit import Asset, GltfCodec, __version__, export_separated_parts
from rigfit.cli import build_parser, main
from rigfit.pipeline.flex import per_part


def test_cli_inspect_reads_glb(box, tmp_path, capsys) -> None:
    path = tmp_path / "cube.glb"
    GltfCodec().write(path, Asset((box(name="cube"),)))
    rc = main(["inspect", str(path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["meshes"][0]["name"] == "cube"
    assert payload["meshes"][0]["vertices"] == 8
    assert payload["meshes"][0]["faces"] == 12
    assert payload["joints"] == 0


def test_cli_inspect_reads_assembly_manifest(box, tmp_path, capsys) -> None:
    base_m = box(size=(0.6, 0.4, 1.6), name="base")
    hat_m = box(center=(0.0, 0.0, 1.0), size=(0.3, 0.3, 0.2), name="hat")
    res = export_separated_parts(base_m, [hat_m], tmp_path / "out", scene_name="demo")
    rc = main(["inspect", str(res["manifest_path"])])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "1.0"
    assert payload["scene"] == "demo"
    assert payload["part_frame"] == "local"
    assert payload["base"]["exists"] is True
    assert len(payload["parts"]) == 1
    assert payload["parts"][0]["name"] == "hat"
    assert payload["parts"][0]["exists"] is True
    assert len(payload["parts"][0]["position"]) == 3
    assert len(payload["parts"][0]["rotation_quat_xyzw"]) == 4


def test_cli_assemble_argument_parsing(tmp_path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["assemble", str(tmp_path / "scene_a"), "--out", str(tmp_path / "out"), "--critic"]
    )
    assert args.command == "assemble"
    assert args.scene_dirs == [tmp_path / "scene_a"]
    assert args.out == tmp_path / "out"
    assert args.critic is True
    assert args.device == "cuda"
    assert args.output_mode == "assembled"
    assert args.part_frame == "local"
    assert args.flex == 1.0
    assert args.part_flex == args.no_stretch == []
    assert args.contact is False

    args_parts = parser.parse_args(
        [
            "assemble",
            str(tmp_path / "scene_a"),
            "--output-mode",
            "parts",
            "--part-frame",
            "world",
            "--flex",
            "2",
            "--part-flex",
            "cape=3",
            "belt=0",
            "--no-stretch",
            "cape",
            "sword",
        ]
    )
    assert args_parts.output_mode == "parts"
    assert args_parts.part_frame == "world"
    assert args_parts.flex == 2.0
    assert args_parts.part_flex == [("cape", 3.0), ("belt", 0.0)]
    assert args_parts.no_stretch == ["cape", "sword"]


@pytest.mark.parametrize("option", [["--no-stretch", "helmat"], ["--part-flex", "helmat=2"]])
def test_cli_assemble_rejects_a_name_that_is_no_part_of_any_scene(option, tmp_path) -> None:
    (tmp_path / "scene_a" / "parts_raw").mkdir(parents=True)
    (tmp_path / "scene_a" / "parts_raw" / "helmet.glb").touch()
    with pytest.raises(ValueError, match="helmat"):
        main(["assemble", str(tmp_path / "scene_a"), *option])


@pytest.mark.parametrize("raw", ["cape", "cape=0.1", "cape=soft", "=2"])
def test_cli_assemble_rejects_an_invalid_part_flex(raw, tmp_path) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["assemble", str(tmp_path / "scene_a"), "--part-flex", raw])


def test_per_part_gives_every_part_the_scenes_flex_unless_it_has_its_own() -> None:
    assert per_part(["cape", "belt"], 2.0, {"belt": 0}, ["cape"]) == {"cape": 2.0, "belt": 0.0}
    with pytest.raises(ValueError, match="no_stretch names no part"):
        per_part(["cape"], 1.0, {}, ["cap"])


@pytest.mark.parametrize("flex", ["0.1", "5", "nan", "inf", "soft"])
def test_cli_assemble_rejects_invalid_flex(flex, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["assemble", str(tmp_path / "scene_a"), "--flex", flex])
    assert exc.value.code == 2
    assert "flex must be a number from 0.25 to 4" in capsys.readouterr().err


def test_cli_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
