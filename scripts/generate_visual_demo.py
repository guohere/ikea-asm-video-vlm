"""Render a visual animated GIF & 4-frame storyboard of real Assembly101 predictions.

Overlays live Ground Truth vs. System-1 (Causal TCN) vs. Offline Bidirectional TCN
action labels, confidence, and scrolling timeline bars directly onto video frames.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import load_config
from ikea_video_vlm.data.ikea_asm import load_action_vocab, load_splits, load_video_frames
from ikea_video_vlm.models.siglip_extractor import (
    HFSigLIPFrameExtractor,
    MockSigLIPFrameExtractor,
    extract_or_load_video_features,
)
from ikea_video_vlm.training.train_tcn import load_tcn_checkpoint, predict_tcn_sequence


PALETTE = [
    (180, 185, 195),  # 0: NA
    (31, 119, 180),   # 1: attach wheel
    (174, 199, 232),  # 2: attach cabin or roof
    (255, 127, 14),   # 3: attach body or bumper
    (255, 187, 120),  # 4: attach interior or mechanism
    (44, 160, 44),    # 5: screw or unscrew part
    (214, 39, 40),    # 6: detach or rework part
    (152, 223, 138),  # 7: inspect or test toy
]


def _color_for(cid: int) -> tuple[int, int, int]:
    return PALETTE[cid % len(PALETTE)]


def _draw_timeline_bar(
    draw: ImageDraw.ImageDraw,
    labels: list[int],
    cur_t: int,
    x0: int,
    y0: int,
    bar_w: int,
    bar_h: int,
    row_label: str,
) -> None:
    n = max(1, len(labels))
    draw.text((8, y0 + 2), row_label, fill=(235, 240, 248))
    for t, cid in enumerate(labels):
        rx0 = x0 + int(t * bar_w / n)
        rx1 = max(rx0 + 1, x0 + int((t + 1) * bar_w / n))
        draw.rectangle([rx0, y0, rx1, y0 + bar_h], fill=_color_for(cid))
    # White playhead cursor at current timestamp
    cx = x0 + int(cur_t * bar_w / n)
    draw.rectangle([cx - 1, y0 - 2, cx + 1, y0 + bar_h + 2], fill=(255, 255, 255))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate animated GIF + storyboard visual demo.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["hf", "mock"], default="hf")
    parser.add_argument("--video-idx", type=int, default=0, help="Index in test split.")
    parser.add_argument("--max-gif-frames", type=int, default=65, help="Max subsampled frames in GIF.")
    parser.add_argument("--out-gif", default="docs/assets/assembly101_live_demo.gif")
    parser.add_argument("--out-storyboard", default="docs/assets/assembly101_storyboard.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    id2name, _ = load_action_vocab(cfg.data.processed_dir)
    splits = load_splits(cfg.data.processed_dir)
    sorted_ids = sorted(id2name.keys())
    res_dir = Path(cfg.outputs.results_dir)

    causal_model, causal_scaler, causal_extra = load_tcn_checkpoint(res_dir / "causal_tcn.pt")
    offline_model, offline_scaler, offline_extra = load_tcn_checkpoint(res_dir / "offline_tcn.pt")
    dinov2_id = causal_extra.get("dinov2_model_id")
    probe_w = causal_extra.get("probe_weights")
    off_probe_w = offline_extra.get("probe_weights", probe_w)
    if causal_extra.get("features_dir"):
        cfg.data.features_dir = str(causal_extra["features_dir"])

    extractor = (
        HFSigLIPFrameExtractor(
            model_id=cfg.models.siglip_model_id,
            dinov2_model_id=dinov2_id,
            workspace_crop_frac=0.75,
        )
        if args.backend == "hf"
        else MockSigLIPFrameExtractor()
    )

    sample = splits["test"][args.video_idx]
    frames = load_video_frames(sample)
    feat = extract_or_load_video_features(
        sample=sample,
        extractor=extractor,
        id2name=id2name,
        cache_dir=cfg.data.features_dir,
        pert_name="clean",
        pert_type="clean",
        seed=cfg.seed,
    )
    _, causal_probs, _ = predict_tcn_sequence(causal_model, causal_scaler, feat.embeddings, probe_weights=probe_w)
    _, offline_probs, _ = predict_tcn_sequence(offline_model, offline_scaler, feat.embeddings, probe_weights=off_probe_w)

    gt_labels = list(sample.frame_labels)
    causal_labels = [sorted_ids[int(i)] for i in np.argmax(causal_probs, axis=-1)]
    offline_labels = [sorted_ids[int(i)] for i in np.argmax(offline_probs, axis=-1)]

    t_total = len(frames)
    step = max(1, t_total // args.max_gif_frames)
    chosen_t = list(range(0, t_total, step))[: args.max_gif_frames]

    W, H = 560, 315
    HUD_H = 112
    rendered: list[Image.Image] = []

    for t in chosen_t:
        canvas = Image.new("RGB", (W, H + HUD_H), (15, 23, 42))
        im_resized = frames[t].resize((W, H), Image.Resampling.BILINEAR)
        canvas.paste(im_resized, (0, 0))
        draw = ImageDraw.Draw(canvas)

        ts = t / max(sample.fps, 1e-6)
        gt_name = id2name[gt_labels[t]]
        c_name = id2name[causal_labels[t]]
        o_name = id2name[offline_labels[t]]
        c_conf = float(np.max(causal_probs[t]))

        # Top translucent-style dark header bar
        draw.rectangle([0, 0, W, 24], fill=(15, 23, 42))
        draw.text((8, 5), f"{sample.video_id[:42]}  |  t = {ts:5.1f}s  |  2.0 Hz", fill=(226, 232, 240))

        # Bottom HUD: textual labels + 3 scrolling timeline bars
        draw.text((8, H + 6),  f"GT: {gt_name[:28]}   |   Offline: {o_name[:28]}", fill=(248, 250, 252))
        draw.text((8, H + 24), f"Causal (0-lookahead): {c_name[:28]} (conf={c_conf:.2f})", fill=(147, 197, 253))

        bar_x = 86
        bar_w = W - bar_x - 12
        _draw_timeline_bar(draw, gt_labels, t, bar_x, H + 46, bar_w, 16, "Ground Truth")
        _draw_timeline_bar(draw, causal_labels, t, bar_x, H + 68, bar_w, 16, "Causal TCN")
        _draw_timeline_bar(draw, offline_labels, t, bar_x, H + 90, bar_w, 16, "Offline TCN")
        rendered.append(canvas)

    out_gif = Path(args.out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    rendered[0].save(
        out_gif,
        save_all=True,
        append_images=rendered[1:],
        duration=220,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated visual demo GIF ({len(rendered)} frames) -> {out_gif}")

    # Also build a crisp 2x2 storyboard PNG for README / GitHub Pages
    pick = [rendered[int(round(q * (len(rendered) - 1)))] for q in (0.12, 0.38, 0.65, 0.88)]
    sb = Image.new("RGB", (W * 2 + 12, (H + HUD_H) * 2 + 12), (255, 255, 255))
    positions = [(0, 0), (W + 12, 0), (0, H + HUD_H + 12), (W + 12, H + HUD_H + 12)]
    for im, pos in zip(pick, positions):
        sb.paste(im, pos)
    out_sb = Path(args.out_storyboard)
    sb.save(out_sb, optimize=True)
    print(f"Saved 2x2 storyboard PNG -> {out_sb}")


if __name__ == "__main__":
    main()
