"""Factory-floor video perturbations for robustness evaluation and LoRA data augmentation."""

from __future__ import annotations

import random
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def apply_center_occlusion(
    frame: Image.Image,
    box_frac: float = 0.30,
    seed: int = 0,
    random_position: bool = False,
) -> Image.Image:
    """Mask out a workspace region to simulate hand/tool/worker-torso occlusion."""
    out = frame.copy()
    w, h = out.size
    bw = max(8, int(round(w * box_frac)))
    bh = max(8, int(round(h * box_frac)))
    if random_position:
        rng = random.Random(seed)
        x0 = rng.randint(0, max(0, w - bw))
        y0 = rng.randint(0, max(0, h - bh))
    else:
        x0 = (w - bw) // 2
        y0 = (h - bh) // 2
    draw = ImageDraw.Draw(out)
    # Dark charcoal occluder mimicking a worker back or tool passing across camera
    draw.rectangle([x0, y0, x0 + bw, y0 + bh], fill=(28, 30, 34))
    return out


def apply_low_light_blur(
    frame: Image.Image,
    brightness: float = 0.45,
    blur_radius: float = 1.6,
) -> Image.Image:
    """Simulate dim industrial lighting + motion/defocus blur."""
    darkened = ImageEnhance.Brightness(frame).enhance(brightness)
    return darkened.filter(ImageFilter.GaussianBlur(radius=blur_radius))


def apply_frame_drop(
    frames: list[Image.Image],
    drop_prob: float = 0.30,
    seed: int = 42,
) -> list[Image.Image]:
    """Simulate camera packet drop / frame freeze by repeating the last received frame."""
    if not frames:
        return []
    rng = random.Random(seed)
    out: list[Image.Image] = [frames[0].copy()]
    for t in range(1, len(frames)):
        if rng.random() < drop_prob:
            out.append(out[-1].copy())
        else:
            out.append(frames[t].copy())
    return out


def apply_video_perturbation(
    frames: list[Image.Image],
    pert_type: str,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> list[Image.Image]:
    """Apply a named factory-floor video perturbation across a frame sequence."""
    cfg = params or {}
    if pert_type == "clean":
        return [f.copy() for f in frames]
    if pert_type == "center_occlusion":
        box_frac = float(cfg.get("box_frac", 0.30))
        random_pos = bool(cfg.get("random_position", False))
        return [
            apply_center_occlusion(
                f, box_frac=box_frac, seed=seed + idx, random_position=random_pos
            )
            for idx, f in enumerate(frames)
        ]
    if pert_type == "low_light_blur":
        brightness = float(cfg.get("brightness", 0.45))
        blur_radius = float(cfg.get("blur_radius", 1.6))
        return [
            apply_low_light_blur(f, brightness=brightness, blur_radius=blur_radius)
            for f in frames
        ]
    if pert_type == "frame_drop":
        drop_prob = float(cfg.get("drop_prob", 0.30))
        return apply_frame_drop(frames, drop_prob=drop_prob, seed=seed)
    raise ValueError(f"Unknown video perturbation type: {pert_type!r}")
