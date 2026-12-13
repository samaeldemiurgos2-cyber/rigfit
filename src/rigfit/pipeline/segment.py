"""Pixel masks of the regions the VLM boxed: SAM 3.1 from a hosted provider where its key is set, else SAM 2.1 on this machine.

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
    if hosted := provider():
        answers, by = _ask_fal(pictures, regions, hosted[1]), "SAM 3.1 (fal)"
    else:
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
        answer = post_json("https://fal.run/fal-ai/sam-3-1/image", {"Authorization": f"Key {key}"}, {
            "image_url": sent[region.view], "prompt": region.text, "apply_mask": False, "return_multiple_masks": True, "max_masks": 4, "include_scores": True, "sync_mode": True,
            "box_prompts": [{"x_min": round(x0 * w), "y_min": round(y0 * h), "x_max": round(x1 * w), "y_max": round(y1 * h)}]}, "hosted SAM 3.1")
        masks = [np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(m["url"], timeout=60).read())).convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127 for m in answer["masks"]]
        return list(zip(masks, answer.get("scores") or [1.0] * len(masks)))

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(ask, regions))


def post_json(url: str, headers: dict, body: dict, who: str) -> dict:
    """The service's answer; asked again where it is busy or cannot be reached for a moment."""
    request = urllib.request.Request(url, json.dumps(body).encode(), {**headers, "Content-Type": "application/json"})
    for wait in (2, 4, 8, None):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if wait is None or (exc.code < 500 and exc.code != 429):  # a refusal stays one
                raise RuntimeError(f"{who}: HTTP {exc.code} {exc.read()[:300]!r}") from exc
        except OSError as exc:
            if wait is None:
                raise RuntimeError(f"{who} cannot be reached: {exc}") from exc
        time.sleep(wait)
    raise AssertionError


def _local_model(device: str):
    try:
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise RuntimeError("SAM 2.1 on this machine needs transformers: pip install transformers") from exc
    return Sam2Processor.from_pretrained(LOCAL_MODEL), Sam2Model.from_pretrained(LOCAL_MODEL).to(device).eval()


def pieces(pictures: Mapping[str, np.ndarray], shown: Mapping[str, np.ndarray], device: str = "cuda", grid: int = 48) -> dict[str, list]:
    """The pieces SAM 2.1 cuts each picture's subject into (boolean tensors, as large as its mask ``shown``), asked at a grid of points on it.
    They may lie in one another; of nearly the same one, the surest is kept."""
    import torch
    import torch.nn.functional as F

    (processor, model), out = _local_model(device), {}
    at = (np.arange(grid) + 0.5) / grid
    with torch.inference_mode():
        for view, picture in pictures.items():
            (h, w), (rows, columns) = picture.shape[:2], shown[view].shape
            seen = processor(images=Image.fromarray(picture), return_tensors="pt").to(device)
            features, on, found = model.get_image_embeddings(seen["pixel_values"]), torch.tensor(shown[view], device=device), []
            points = [[x * w, y * h] for y in at for x in at if shown[view][int(y * rows), int(x * columns)]]
            for i in range(0, len(points), 64):
                some = points[i : i + 64]
                prompt = processor(original_sizes=seen["original_sizes"], input_points=[[[p] for p in some]], input_labels=[[[1]] * len(some)], return_tensors="pt").to(device)
                answer = model(image_embeddings=features, input_points=prompt["input_points"], input_labels=prompt["input_labels"], multimask_output=True)
                logits, score = answer.pred_masks[0].flatten(0, 1).float(), answer.iou_scores[0].flatten()
                steady = (logits > 1).sum((1, 2)) / (logits > -1).sum((1, 2)).clamp(min=1)  # how little the mask depends on where it is cut off
                good = (score > 0.75) & (steady > 0.85)
                if good.any():
                    found += zip(score[good].tolist(), F.interpolate(logits[good][:, None], (rows, columns), mode="bilinear")[:, 0] > 0)
            kept: list = []
            for _, mask in sorted(found, key=lambda f: -f[0]):
                mask = mask & on
                if mask.sum() > 60 and not any((mask & k).sum() > 0.85 * (mask | k).sum() for k in kept):
                    kept.append(mask)
            out[view] = kept
    return out


def _ask_local(pictures: Mapping[str, np.ndarray], regions: Sequence[Region], device: str) -> list[list[tuple[np.ndarray, float]]]:
    import torch

    processor, model = _local_model(device)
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
