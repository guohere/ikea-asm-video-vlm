"""Prepare IKEA ASM cross-environment splits (official disk data or offline synthetic fallback)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import load_config
from ikea_video_vlm.data.ikea_asm import (
    build_synthetic_ikea_dataset,
    prepare_official_ikea_asm,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IKEA ASM video timeline manifests.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--source",
        choices=["ikea_asm", "synthetic"],
        default="ikea_asm",
        help="Use 'ikea_asm' for real official IKEA ASM files, or 'synthetic' for CPU verification.",
    )
    parser.add_argument("--raw-dir", default=None, help="Override raw IKEA ASM directory.")
    parser.add_argument("--processed-dir", default=None, help="Override output processed directory.")
    parser.add_argument("--max-videos", type=int, default=None, help="Optional cap on official videos.")
    parser.add_argument(
        "--synthetic-counts",
        type=int,
        nargs=3,
        default=[16, 6, 10],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Video counts for synthetic mode.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = args.raw_dir or cfg.data.raw_dir
    processed_dir = args.processed_dir or cfg.data.processed_dir

    if args.source == "ikea_asm":
        splits, id2name, na_id = prepare_official_ikea_asm(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            camera_view=cfg.data.camera_view,
            sample_fps=cfg.data.sample_fps,
            seed=cfg.seed,
            max_videos=args.max_videos,
        )
    else:
        splits, id2name, na_id = build_synthetic_ikea_dataset(
            processed_dir=processed_dir,
            sample_fps=cfg.data.sample_fps,
            seed=cfg.seed,
            videos_per_split=tuple(args.synthetic_counts),
            render_frames=True,
        )

    print(f"Prepared dataset source={args.source} -> {processed_dir}")
    print(f"Verified action classes: {len(id2name)} (na_id={na_id})")
    for split_name in ("train", "val", "test"):
        vids = splits[split_name]
        total_frames = sum(v.num_frames for v in vids)
        envs = sorted({v.environment for v in vids})
        prods = sorted({v.product for v in vids})
        print(
            f"  {split_name:5s}: {len(vids):3d} videos | {total_frames:6d} frames @ {cfg.data.sample_fps:.1f} fps "
            f"| envs={envs} | products={len(prods)}"
        )


if __name__ == "__main__":
    main()
