"""The whole pipeline on a small scene: a diamond, and a smaller one that the pictures show over its tip."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from rigfit import Asset, GltfCodec
from rigfit.core.types import Mesh

torch = pytest.importorskip("torch")
pytest.importorskip("nvdiffrast")

from rigfit.pipeline import common as C  # noqa: E402
from rigfit.pipeline import grounding, solve_pose  # noqa: E402
from rigfit.pipeline.pipeline import assemble_scene  # noqa: E402

SIZE = 400
RED = torch.tensor([0.8, 0.1, 0.1])


def diamond(centre, size, name: str) -> Mesh:
    """All of its outline is aslant: the flat sides of a box, seen end-on, are nothing that could be fitted."""
    ends = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    return Mesh(ends * np.array(size) / 2 + centre, np.array(faces), name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_part_is_put_where_the_pictures_show_it(monkeypatch, tmp_path) -> None:
    body, hat = diamond((0, 0, 0), (1.0, 0.6, 2.0), "base"), diamond((0, 0, 0.9), (0.6, 0.5, 0.5), "hat")  # over its tip; z is up
    scene, ren = tmp_path / "scene", C.NvDiffRenderer(device="cuda")
    (scene / "views").mkdir(parents=True)
    (scene / "parts_raw").mkdir()
    (scene / "meta.json").write_text(json.dumps({"up_axis": "+Y", "forward_axis": "+Z"}))
    GltfCodec().write(scene / "base.glb", Asset((body,)))
    GltfCodec().write(scene / "parts_raw" / "hat.glb", Asset((diamond((3, 0, 0), (6.0, 5.0, 5.0), "hat"),)))  # elsewhere, and ten times too large
    *_, up, fwd = C.load_pair_scene(scene)
    axes = C.build_cardinal_axes(up, fwd)
    cams = [C.OrthoCamera(v, *axes[v], np.array([0.0, 0.0, 0.15], np.float32), 150.0, SIZE) for v in C.CARDINAL_VIEWS]
    seen = []
    for mesh in (body, hat):
        g = C.build_gpu_mesh(mesh, mesh.name, center=False, proxy_faces=100, device="cuda")
        colour = g.vcol_full if mesh is body else RED.cuda().expand_as(g.vcol_full)
        seen.append(ren.render_views_vcol(g.verts_full, g.faces_full, colour, g.norms_full, cams, resolution=SIZE, shade=True, antialias=False, bg_color=1.0))
    masks, found = {}, {}
    for i, view in enumerate(C.CARDINAL_VIEWS):
        masks[view] = (seen[1][1][i, ..., 0] > 0.5).cpu().numpy()
        picture = np.where(masks[view][..., None], seen[1][0][i].cpu().numpy(), seen[0][0][i].cpu().numpy())
        Image.fromarray((picture * 255).astype(np.uint8)).save(scene / "views" / f"{view}.png")
        ys, xs = np.nonzero(masks[view])
        found[view] = [{"box_2d": [int(c * 1000 / SIZE) for c in (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1)], "pos_points": [], "neg_points": []}]
    answer = {"parts": {"PART_1": {"sam_prompt": "red hat", "instance_count": 1, "layer_over": [], "views": found}}}
    monkeypatch.setattr(grounding, "_ask_gemini", lambda *_: answer)
    monkeypatch.setattr(grounding.S, "segment", lambda pictures, regions, device: ([masks[r.view] for r in regions], "nobody"))
    monkeypatch.setattr(solve_pose, "resemblance", lambda pictures, masks, scenes: torch.ones(len(scenes), device=scenes.device))  # its model is large
    assemble_scene(scene, tmp_path / "out", gemini_model="gemini-x", output_mode="parts", part_frame="world")
    got = np.concatenate([m.vertices for m in GltfCodec().read(next((tmp_path / "out").rglob("hat.glb"))).meshes])
    assert np.allclose(got.min(0), hat.vertices.min(0), atol=0.08) and np.allclose(got.max(0), hat.vertices.max(0), atol=0.08)
