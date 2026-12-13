"""Pixel masks of the regions the VLM boxed: SAM 3.1 from a hosted provider where its key is set, else (or if that fails) SAM 2.1 on this machine.

A hosted model is asked one question a region: the part's description and its box. The local one, which
takes no words, is asked with the VLM's points and the box, and with each alone. Either answers with several
masks; the one taken fits the box and the points best. SAM 2.1 needs ``transformers`` and fetches its weights once.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

PROVIDERS = {"fal": ("FAL_KEY", "FAL_API_KEY")}  # and the environment variables its key may be in
LOCAL_MODEL = "facebook/sam2.1-hiera-large"


@dataclass(frozen=True)
class Region:
    view: str
    text: str
    box: tuple[float, float, float, float]  # left, top, right, bottom, as shares of the picture
    inside: tuple[tuple[float, float], ...] = ()  # points (x, y) on the part, as shares of the picture
    outside: tuple[tuple[float, float], ...] = ()  # and points near it that are not


def provider() -> tuple[str, str] | None:
    """The first hosted provider with a key in the environment, and the key."""
    return next(((name, os.environ[v]) for name, variables in PROVIDERS.items() for v in variables if os.environ.get(v)), None)


def segment(pictures: Mapping[str, np.ndarray], regions: Sequence[Region], device: str = "cuda") -> tuple[list[np.ndarray], str]:
    """One mask per region, as large as its picture (H, W, 3), and what made them."""
    answers = None
    if hosted := provider():
        try:
            answers, by = _ask_fal(pictures, regions, hosted[1]), "SAM 3.1 (fal)"
        except (RuntimeError, OSError) as exc:
            warnings.warn(f"{exc}; using SAM 2.1 on this machine", stacklevel=2)
    if answers is None:
        answers, by = _ask_local(pictures, regions, device), "SAM 2.1 (local)"
    nothing = {view: np.zeros(p.shape[:2], bool) for view, p in pictures.items()}
    return [max(a, key=lambda found, r=r: found[1] * fits(found[0], r), default=(nothing[r.view], 0.0))[0] for r, a in zip(regions, answers, strict=True)], by


def fits(mask: np.ndarray, region: Region) -> float:
    """From 0 to 1: how well the box around the mask overlaps the region's, times the share of the points on the right side of it."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0.0
    h, w = mask.shape
    a, b = (xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h), region.box
    both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    either = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    right = [bool(mask[min(int(y * h), h - 1), min(int(x * w), w - 1)]) == on for on, points in ((True, region.inside), (False, region.outside)) for x, y in points]
    return both / either * (float(np.mean(right)) if right else 1.0)


def _ask_fal(pictures: Mapping[str, np.ndarray], regions: Sequence[Region], key: str) -> list[list[tuple[np.ndarray, float]]]:
    def encoded(picture: np.ndarray) -> str:
        buffer = io.BytesIO()
        Image.fromarray(picture).save(buffer, "PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    sent = {view: encoded(p) for view, p in pictures.items()}

    def ask(region: Region) -> list[tuple[np.ndarray, float]]:
        h, w = pictures[region.view].shape[:2]
        x0, y0, x1, y1 = region.box
        answer = _post("https://fal.run/fal-ai/sam-3-1/image", key, {
            "image_url": sent[region.view], "prompt": region.text, "apply_mask": False, "return_multiple_masks": True, "max_masks": 4, "include_scores": True, "sync_mode": True,
            "box_prompts": [{"x_min": round(x0 * w), "y_min": round(y0 * h), "x_max": round(x1 * w), "y_max": round(y1 * h)}]})
        masks = [np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(m["url"], timeout=60).read())).convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127 for m in answer["masks"]]
        return list(zip(masks, answer.get("scores") or [1.0] * len(masks)))

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(ask, regions))


def _post(url: str, key: str, body: dict) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Authorization": f"Key {key}", "Content-Type": "application/json"})
    for wait in (2, 4, 8, None):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if wait is None or (exc.code < 500 and exc.code != 429):  # a refusal stays one
                raise RuntimeError(f"hosted SAM 3.1: HTTP {exc.code} {exc.read()[:300]!r}") from exc
        except OSError as exc:
            if wait is None:
                raise RuntimeError(f"hosted SAM 3.1 cannot be reached: {exc}") from exc
        time.sleep(wait)
    raise AssertionError


def _ask_local(pictures: Mapping[str, np.ndarray], regions: Sequence[Region], device: str) -> list[list[tuple[np.ndarray, float]]]:
    import torch

    try:
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise RuntimeError(f"no masks: set {' or '.join(v for names in PROVIDERS.values() for v in names)} for hosted SAM 3.1, or install transformers for SAM 2.1 on this machine") from exc
    processor, model = Sam2Processor.from_pretrained(LOCAL_MODEL), Sam2Model.from_pretrained(LOCAL_MODEL).to(device).eval()
    answers: list[list[tuple[np.ndarray, float]]] = [[] for _ in regions]
    with torch.inference_mode():
        for view, picture in pictures.items():
            h, w = picture.shape[:2]
            seen = processor(images=Image.fromarray(picture), return_tensors="pt").to(device)
            features = model.get_image_embeddings(seen["pixel_values"])
            for i in [i for i, r in enumerate(regions) if r.view == view]:
                r = regions[i]
                points = [[x * w, y * h] for x, y in (*r.inside, *r.outside)]
                box = {"input_boxes": [[[r.box[0] * w, r.box[1] * h, r.box[2] * w, r.box[3] * h]]]}
                dots = {"input_points": [[points]], "input_labels": [[[1] * len(r.inside) + [0] * len(r.outside)]]}
                for asked in (box | dots, box, dots) if r.inside else (box,):
                    prompt = processor(original_sizes=seen["original_sizes"], return_tensors="pt", **asked).to(device)
                    out = model(image_embeddings=features, multimask_output=True, **{k: prompt[k] for k in asked})
                    masks = processor.post_process_masks(out.pred_masks.cpu(), seen["original_sizes"].cpu())[0][0].numpy()
                    answers[i] += zip(masks > 0, out.iou_scores[0, 0].tolist())
    return answers
