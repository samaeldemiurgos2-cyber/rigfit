"""The settings file: what it accepts, and how the command line, the file and the defaults come together."""

from __future__ import annotations

import pytest

from partfit.cli import main
from partfit.config import load_config, save_config

FILE = """
warp: none
contact: true
parts:
  cape: {affine: false, deform: 3}
  belt: {deform: 0}
"""


def _scene(tmp_path, *parts):
    scene = tmp_path / "scene_a"
    (scene / "parts_raw").mkdir(parents=True)
    for p in parts:
        (scene / "parts_raw" / f"{p}.glb").touch()
    return scene


def test_config_reads_yaml_and_json_and_what_a_run_wrote(tmp_path) -> None:
    (tmp_path / "a.yaml").write_text(FILE, encoding="utf-8")
    (tmp_path / "a.json").write_text('{"warp": "none", "contact": true, "parts": {"cape": {"affine": false, "deform": 3}, "belt": {"deform": 0}}}', encoding="utf-8")
    want = {"warp": "none", "contact": True, "parts": {"cape": {"affine": False, "deform": 3.0}, "belt": {"deform": 0.0}}}
    assert load_config(tmp_path / "a.yaml") == load_config(tmp_path / "a.json") == want
    save_config(tmp_path / "b.yaml", {"warp": "none", "contact": True}, want["parts"])
    assert load_config(tmp_path / "b.yaml") == want


@pytest.mark.parametrize("text", ["wrap: none", "warp: both", "contact: 2", "parts: {cape: {flex: 1}}", "parts: {cape: {deform: 9}}", "parts: [cape]", "parts: {cape: 2}", "- warp", "a: ["])
def test_config_says_what_is_wrong(text, tmp_path) -> None:
    (tmp_path / "a.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="a.yaml"):
        load_config(tmp_path / "a.yaml")


def test_the_command_line_comes_before_the_file_and_the_file_before_the_defaults(tmp_path, monkeypatch) -> None:
    pytest.importorskip("nvdiffrast")
    import partfit.pipeline.common
    import partfit.pipeline.pipeline

    used = {}

    def assemble(scene_dir, out_dir, **settings):
        used.update(settings)
        return {"pair": scene_dir.name, "total_s": 0.0, "crossings_before": 0, "crossings_after": 0}

    monkeypatch.setattr(partfit.pipeline.common, "NvDiffRenderer", lambda **_: None)
    monkeypatch.setattr(partfit.pipeline.pipeline, "assemble_scene", assemble)
    (tmp_path / "a.yaml").write_text(FILE, encoding="utf-8")
    scene = _scene(tmp_path, "cape", "belt", "boots")
    main(["assemble", str(scene), "--config", str(tmp_path / "a.yaml"), "--deform", "cape=2", "--no-contact"])
    assert used["warp"] == "none" and used["contact"] is False and used["output_mode"] == "assembled"
    assert used["deform"] == {"cape": 2.0, "belt": 0.0, "boots": 1.0}
    assert used["affine"] == {"cape": False, "belt": True, "boots": True}


def test_a_config_for_a_part_that_is_not_there_is_refused(tmp_path) -> None:
    (tmp_path / "a.yaml").write_text(FILE, encoding="utf-8")
    with pytest.raises(ValueError, match="belt"):
        main(["assemble", str(_scene(tmp_path, "cape")), "--config", str(tmp_path / "a.yaml")])
