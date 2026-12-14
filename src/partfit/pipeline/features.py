"""What a place in a picture looks like, and from that how much renderings of a part look like the pictures of it.

Colours and outlines cannot tell a part from the same part turned half round; what is drawn on it can.
DINOv2 patch features say what is drawn where, whatever the exact colours and the shading.
"""

from __future__ import annotations

from functools import lru_cache

import timm
import torch
import torch.nn.functional as F

MODEL = "vit_base_patch14_dinov2.lvd142m"
ROOM = 1.5  # the square looked at is this many times as wide as the part is in the picture: the part, and what it sits on


@lru_cache(maxsize=1)
def _model(device: str):
    model = timm.create_model(MODEL, pretrained=True, num_classes=0).to(device).eval()
    cfg = model.pretrained_cfg
    return model, torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1), torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1), cfg["input_size"][-1]


@torch.no_grad()
def patches(images: torch.Tensor) -> torch.Tensor:
    """(N, g, g, C) the features, of length one, of the g x g patches of images (N, 3, H, W) from 0 to 1."""
    model, mean, std, size = _model(str(images.device))
    images = F.interpolate(images, size=(size, size), mode="bilinear", antialias=True, align_corners=False) if images.shape[-2:] != (size, size) else images
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=images.is_cuda):
        found = model.forward_features((images - mean) / std)[:, model.num_prefix_tokens :]
    side = int(found.shape[1] ** 0.5)
    return F.normalize(found.float(), dim=-1).unflatten(1, (side, side))


@torch.no_grad()
def resemblance(pictures: torch.Tensor, masks: torch.Tensor, shown: torch.Tensor) -> torch.Tensor:
    """(K,) how much each of K renderings of the scene (K, V, H, W, 3) looks like the pictures (V, H, W, 3) where those show a part: masks (V, H, W).

    Out of every picture, and out of every rendering through its camera, the square ROOM times as wide as the part's pixels is cut. A patch of the picture
    is as alike as the most similar of the nine rendered patches at and around its place, by the cosine between their features: a part that sits a little
    off still shows the same. The answer is the mean over a picture's patches, by how much of each the part covers, and over the pictures, by how many pixels of the
    part each shows: one that barely shows it has little to say. Zero if no picture shows it.
    """
    size = _model(str(pictures.device))[-1]
    total, weight = pictures.new_zeros(shown.shape[0]), pictures.new_zeros(())
    for picture, mask, drawn in zip(pictures, masks, shown.unbind(1)):
        ys, xs = torch.where(mask)
        if not len(ys):
            continue
        (height, width), (y0, y1, x0, x1) = mask.shape, (float(a) for a in (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
        half = ROOM * max((x1 - x0) / width, (y1 - y0) / height)
        square = F.affine_grid(pictures.new_tensor([[[half, 0.0, (x0 + x1) / width - 1.0], [0.0, half, (y0 + y1) / height - 1.0]]]), (1, 1, size, size), align_corners=False)
        images = F.grid_sample(torch.cat([picture[None], drawn]).permute(0, 3, 1, 2), square.expand(len(drawn) + 1, -1, -1, -1), padding_mode="border", align_corners=False)
        seen = patches(images)
        side = seen.shape[1]
        covered = F.adaptive_avg_pool2d(F.grid_sample(mask[None, None].float(), square, align_corners=False), side).flatten()
        around = F.pad(seen[1:], (0, 0, 1, 1, 1, 1))
        alike = torch.stack([(around[:, i : i + side, j : j + side].flatten(1, 2) * seen[:1].flatten(1, 2)).sum(-1) for i in range(3) for j in range(3)]).amax(0)
        total += (alike * covered).sum(1) / covered.sum().clamp(min=1e-6) * len(ys)
        weight += len(ys)
    return total / weight.clamp(min=1e-6)
