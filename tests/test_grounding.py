"""Where Stage 2 gets its answer from: Gemini, what it said before, or nobody."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from types import SimpleNamespace  # noqa: E402

from partfit.pipeline import common as C  # noqa: E402
from partfit.pipeline import grounding as G  # noqa: E402


@pytest.fixture
def ask(monkeypatch, tmp_path):
    """Runs Stage 2 on one picture of one part; returns who was asked, and what came of it."""
    asked = []
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", *G.RESOLD):
        monkeypatch.delenv(k, raising=False)

    def gemini(views, concepts, parts, ren, model):
        asked.append(model)
        return {"parts": {"PART_1": {"description": "red hat", "boxes": {"front": [250, 250, 750, 750]}}}}

    def nobody(*_):
        asked.append("none")
        return {"front": mask.astype(np.int32)}

    monkeypatch.setattr(G, "_call_gemini", gemini)
    monkeypatch.setattr(G, "label_pictures", nobody)
    monkeypatch.setattr(G.S, "segment", lambda pictures, regions, device: ([mask] * len(regions), "SAM"))
    views = {"front": SimpleNamespace(rgb=np.zeros((40, 40, 3), np.uint8), fg=np.ones((40, 40), bool), cam=None)}

    def run(model=None):
        asked.clear()
        found = G.ground_parts_in_concepts(views, {"front": np.zeros((40, 40, 3), np.uint8)}, {"hat": None}, {"hat": None}, None, None, tmp_path, model)
        assert np.array_equal(found.label_maps["front"] == 1, mask)
        return list(asked)

    return run


def test_gemini_is_asked_where_there_is_a_key_and_otherwise_nobody(ask, monkeypatch, tmp_path) -> None:
    with pytest.warns(UserWarning, match="GEMINI_API_KEY"):
        assert ask() == ["none"]
    for f in tmp_path.iterdir():
        f.unlink()
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert ask() == [G.GEMINI]
    assert ask() == []  # saved


def test_what_was_saved_for_another_model_is_not_used(ask, tmp_path) -> None:
    assert ask("gemini-a") == ["gemini-a"]
    assert ask("gemini-a") == ask() == []
    assert ask("gemini-b") == ["gemini-b"]
    assert ask("none") == ["none"]
    assert json.loads((tmp_path / "stage2_grounding.json").read_text())["gemini_model"] == "none"


@pytest.mark.parametrize(("key", "reply"), [
    ("GEMINI_API_KEY", lambda text: {"candidates": [{"content": {"parts": [{"text": text}]}}]}),
    ("AI_GATEWAY_API_KEY", lambda text: {"choices": [{"message": {"content": text}}]}),
    ("OPENROUTER_API_KEY", lambda text: {"choices": [{"message": {"content": text}}]}),
])
def test_gemini_can_be_asked_with_any_of_the_keys(monkeypatch, key, reply) -> None:
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", *G.RESOLD):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(key, "secret")
    sent = []
    monkeypatch.setattr(G, "post_json", lambda url, headers, body, who: sent.append((url, headers, body, who)) or reply('{"parts": {}}'))
    assert G._ask_gemini("gemini-x", ["where?", np.zeros((4, 4, 3), np.uint8)], G._answer_schema(["PART_1"], ["front"])) == {"parts": {}}
    url, headers, body, who = sent[0]
    assert "secret" in str(headers) and "secret" not in url + str(body) + who
    assert "gemini-x" in url + str(body)


def test_two_parts_named_the_wrong_way_in_the_back_are_exchanged() -> None:
    cams = {v: C.OrthoCamera(v, *axes, np.zeros(3), 100.0, 400) for v, axes in C.build_cardinal_axes(np.array([0.0, 0, 1]), np.array([0.0, -1, 0])).items()}
    left, right, hat = [800, 520, 950, 630], [800, 370, 950, 480], [50, 260, 400, 740]
    wrong = {"boot_l": {"front": left, "back": left}, "boot_r": {"front": right, "back": right}, "hat": {"front": hat, "back": hat}}
    G._one_place(wrong, cams)
    assert wrong == {"boot_l": {"front": left, "back": right}, "boot_r": {"front": right, "back": left}, "hat": {"front": hat, "back": hat}}
    kept = {p: dict(b) for p, b in wrong.items()}
    G._one_place(kept, cams)
    assert kept == wrong
