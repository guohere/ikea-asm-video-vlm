"""Prepare temporal action segmentation dataset splits (Assembly101 HF, official IKEA ASM, or synthetic)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import load_config
from ikea_video_vlm.data.assembly101 import ASSEMBLY101_HF_REPO, prepare_assembly101_hf
from ikea_video_vlm.data.ikea_asm import (
    build_synthetic_ikea_dataset,
    prepare_official_ikea_asm,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare video timeline manifests for Assembly101 / IKEA ASM.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--source",
        choices=["assembly101", "ikea_asm", "synthetic"],
        default="assembly101",
        help="'assembly101' (Hugging Face HD videos), 'ikea_asm' (local disk), or 'synthetic' (CPU smoke test).",
    )
    parser.add_argument("--raw-dir", default=None, help="Override raw directory (or Assembly101 coarse dir).")
    parser.add_argument("--processed-dir", default=None, help="Override output processed directory.")
    parser.add_argument("--camera", default="C10095_rgb_low.mp4", help="Assembly101 fixed workstation camera.")
    parser.add_argument("--hf-repo", default=ASSEMBLY101_HF_REPO, help="Hugging Face dataset repo for Assembly101.")
    parser.add_argument("--max-videos", type=int, default=None, help="Optional cap on number of videos.")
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
    processed_dir = args.processed_dir or cfg.data.processed_dir

    if args.source == "assembly101":
        coarse_dir = args.raw_dir or "data/assembly101_coarse"
        splits, id2name, na_id = prepare_assembly101_hf(
            coarse_dir=coarse_dir,
            processed_dir=processed_dir,
            camera_name=args.camera,
            sample_fps=cfg.data.sample_fps,
            seed=cfg.seed,
            max_videos=args.max_videos,
            hf_repo_id=args.hf_repo,
        )
    elif args.source == "ikea_asm":
        raw_dir = args.raw_dir or cfg.data.raw_dir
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

    print(f"\nPrepared dataset source={args.source} -> {processed_dir}")
    print(f"Verified action classes: {len(id2name)} (na_id={na_id})")
    for cid, cname in sorted(id2name.items()):
        print(f"  {cid}: {cname}")

    for split_name in ("train", "val", "test"):
        vids = splits[split_name]
        total_frames = sum(v.num_frames for v in vids)
        envs = sorted({v.environment for v in vids})
        prods = sorted({v.product for v in vids})
        class_dist = Counter(y for v in vids for y in v.frame_labels)
        dist_str = ", ".join(f"{k}:{class_dist.get(k, 0)}" for k in sorted(id2name.keys()))
        print(
            f"  {split_name:5s}: {len(vids):3d} videos | {total_frames:6d} frames @ {cfg.data.sample_fps:.1f} fps "
            f"| groups={len(envs)} | products={prods}"
        )
        print(f"         frame counts -> {dist_str}")


if __name__ == "__main__":
    main()
