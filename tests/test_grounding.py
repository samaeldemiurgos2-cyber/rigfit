"""Where Stage 2 gets its answer from: Gemini, what it said before, or nobody."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from types import SimpleNamespace  # noqa: E402

from rigfit.pipeline import grounding as G  # noqa: E402
from rigfit.pipeline.match import is_pair  # noqa: E402

BOX = {"box_2d": [250, 250, 750, 750], "pos_points": [[500, 500]], "neg_points": []}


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
        return {"parts": {"PART_1": {"sam_prompt": "red hat", "instance_count": 1, "layer_over": [], "views": {"front": BOX, "back": None}}}}  # one instance, not in a list

    def nobody(*_):
        asked.append("none")
        return {"front": mask.astype(np.int32)}

    monkeypatch.setattr(G, "_call_gemini", lambda *a: G._as_lists(gemini(*a)))
    monkeypatch.setattr(G, "label_pictures", nobody)
    monkeypatch.setattr(G.S, "segment", lambda pictures, regions, device: ([mask] * len(regions), "SAM"))
    camera = SimpleNamespace(world_to_px=lambda p: np.array([[20.0, 20.0]]))
    views = {"front": SimpleNamespace(rgb=np.zeros((40, 40, 3), np.uint8), fg=np.ones((40, 40), bool), cam=camera)}

    def run(model=None):
        asked.clear()
        found = G.ground_parts_in_concepts(views, {"front": np.zeros((40, 40, 3), np.uint8)}, {"hat": None}, {"hat": None}, SimpleNamespace(verts_full=torch.zeros(2, 3)), None, tmp_path, model)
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


def test_a_part_seen_left_and_right_but_never_in_the_middle_is_a_pair() -> None:
    boots, hat, pouch = (np.zeros((40, 40), bool) for _ in range(3))
    boots[30:, 8:14] = boots[30:, 26:32] = True
    hat[:10, 10:30] = True
    pouch[20:25, 8:12] = True
    assert is_pair([(boots, 20.0), (boots, 20.0)])
    assert not is_pair([(hat, 20.0)]) and not is_pair([(pouch, 20.0)]) and not is_pair([(boots, 20.0), (hat, 20.0)])
