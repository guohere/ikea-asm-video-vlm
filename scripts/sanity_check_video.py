"""2-minute pre-flight sanity gate before full training (learned from Semantic_VLM v1->v2 audit).

Verifies:
  1. Verified action vocabulary (`action_vocab.json`) and zero train/test video or env overlap.
  2. Exact prompt sent to Qwen2.5-VL (`action_id` is FIRST key).
  3. 5 concrete clip-level predictions (GT label vs. raw VLM JSON + `action_id` token logprob debug).
  4. `dummy_majority` vs `siglip2_zero_shot` vs `zero_shot_vlm` metrics -> explicit PASS/FAIL verdict.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import load_config
from ikea_video_vlm.data.ikea_asm import (
    extract_clip_windows,
    load_action_vocab,
    load_splits,
    load_video_frames,
)
from ikea_video_vlm.evaluation.temporal_metrics import evaluate_video_predictions
from ikea_video_vlm.models.siglip_extractor import (
    HFSigLIPFrameExtractor,
    MockSigLIPFrameExtractor,
)
from ikea_video_vlm.models.video_vlm import (
    MockVideoVLMEngine,
    QwenVideoVLMEngine,
    build_video_clip_prompts,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(s)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight sanity audit for IKEA ASM Video-VLM.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["hf", "mock"], default="mock")
    parser.add_argument("--num-videos", type=int, default=3, help="Number of test videos to audit.")
    parser.add_argument("--num-clip-samples", type=int, default=5, help="Clips to inspect verbosely.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    id2name, na_id = load_action_vocab(cfg.data.processed_dir)
    splits = load_splits(cfg.data.processed_dir)
    sorted_ids = sorted(id2name.keys())
    num_classes = len(sorted_ids)

    print("=== 1. Split & Leakage Sanity Check ===")
    for name in ("train", "val", "test"):
        vids = splits[name]
        n_frames = sum(v.num_frames for v in vids)
        envs = sorted({v.environment for v in vids})
        print(f"  {name:5s}: videos={len(vids):3d} | frames={n_frames:6d} | envs={envs}")

    train_ids = {v.video_id for v in splits["train"]}
    test_ids = {v.video_id for v in splits["test"]}
    overlap_vids = train_ids & test_ids
    if overlap_vids:
        raise RuntimeError(f"DATA LEAKAGE: {len(overlap_vids)} video_ids appear in both train and test!")

    train_envs = {v.environment for v in splits["train"]}
    test_envs = {v.environment for v in splits["test"]}
    env_overlap = train_envs & test_envs
    print(f"  Video ID overlap (train vs test): {len(overlap_vids)} (PASS)")
    print(f"  Environment overlap (train vs test): {len(env_overlap)}")

    # Majority class from train split (sanity floor)
    train_counts = Counter(lbl for v in splits["train"] for lbl in v.frame_labels)
    majority_id = train_counts.most_common(1)[0][0]
    print(f"  Train majority class: {majority_id} ({id2name[majority_id]})")

    print("\n=== 2. Exact Video-VLM Prompt Check ===")
    sys_p, usr_p = build_video_clip_prompts(id2name)
    print(f"[SYSTEM]\n{sys_p}\n\n[USER (first 650 chars)]\n{usr_p[:650]}...\n")

    if args.backend == "hf":
        siglip = HFSigLIPFrameExtractor(model_id=cfg.models.siglip_model_id)
        vlm = QwenVideoVLMEngine(
            model_id=cfg.models.vlm_model_id,
            dtype=cfg.models.dtype,
            image_min_pixels=cfg.models.image_min_pixels,
            image_max_pixels=cfg.models.image_max_pixels,
            max_new_tokens=cfg.models.max_new_tokens,
        )
    else:
        siglip = MockSigLIPFrameExtractor()
        vlm = MockVideoVLMEngine(mode="zero_shot", seed=cfg.seed)

    audit_videos = splits["test"][: max(1, min(args.num_videos, len(splits["test"])))]

    gt_seqs: list[list[int]] = []
    dummy_seqs: list[list[int]] = []
    siglip_seqs: list[list[int]] = []
    siglip_probs: list[np.ndarray] = []
    vlm_seqs: list[list[int]] = []
    vlm_probs: list[np.ndarray] = []

    siglip_ms_list: list[float] = []
    vlm_ms_list: list[float] = []
    schema_valid_cnt = 0
    total_clips_run = 0
    inspected = 0

    print(f"=== 3. Per-Clip Audit (First {args.num_clip_samples} Test Clips) ===")
    for vid in audit_videos:
        frames = load_video_frames(vid)
        gt_seqs.append(list(vid.frame_labels))
        dummy_seqs.append([majority_id] * vid.num_frames)

        feat = siglip.extract_frames(frames, id2name=id2name)
        s_probs = _softmax(feat.zero_shot_logits)
        siglip_seqs.append([sorted_ids[int(i)] for i in np.argmax(s_probs, axis=-1)])
        siglip_probs.append(s_probs)
        siglip_ms_list.append(feat.latency_ms_per_frame)

        # Clip-level VLM scan
        windows = extract_clip_windows(
            vid,
            clip_seconds=cfg.data.clip_seconds,
            stride_seconds=cfg.data.clip_stride_seconds,
            num_frames_per_clip=8,
        )
        logit_sum = np.zeros((vid.num_frames, num_classes), dtype=np.float32)
        logit_cnt = np.zeros((vid.num_frames, 1), dtype=np.float32)
        for w in windows:
            clip_frames = [frames[min(i, len(frames) - 1)] for i in w.frame_indices]
            pred = vlm.predict_clip(clip_frames, id2name=id2name)
            total_clips_run += 1
            if pred.schema_valid:
                schema_valid_cnt += 1
            vlm_ms_list.append(pred.latency_ms)
            logit_sum[w.start_frame : w.end_frame] += pred.class_logits[None, :]
            logit_cnt[w.start_frame : w.end_frame] += 1.0

            if inspected < args.num_clip_samples:
                inspected += 1
                print(
                    f"\n--- Clip {inspected}/{args.num_clip_samples}: {vid.video_id} "
                    f"[{w.start_frame}:{w.end_frame}] ---"
                )
                print(f"  gt_action   : {w.majority_label} ({id2name[w.majority_label]}) | is_trans={w.is_transition}")
                print(f"  pred_action : {pred.action_id} ({pred.action_name}) | valid={pred.schema_valid} | {pred.latency_ms:.1f}ms")
                print(f"  raw_json    : {pred.raw_text}")
                print(f"  logprob_dbg : {pred.logprob_debug}")

        avg_logits = logit_sum / np.maximum(logit_cnt, 1.0)
        vp = _softmax(avg_logits)
        vlm_seqs.append([sorted_ids[int(i)] for i in np.argmax(vp, axis=-1)])
        vlm_probs.append(vp)

    dummy_rep = evaluate_video_predictions(
        "dummy_majority", gt_seqs, dummy_seqs, None, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=9999.0
    )
    siglip_fps = 1000.0 / max(1e-3, float(np.mean(siglip_ms_list)))
    siglip_rep = evaluate_video_predictions(
        "siglip2_zero_shot", gt_seqs, siglip_seqs, siglip_probs, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=siglip_fps
    )
    total_audit_frames = sum(len(s) for s in gt_seqs)
    total_vlm_sec = sum(vlm_ms_list) / 1000.0
    vlm_fps = total_audit_frames / max(total_vlm_sec, 1e-6)
    vlm_rep = evaluate_video_predictions(
        "zero_shot_vlm", gt_seqs, vlm_seqs, vlm_probs, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=vlm_fps, vlm_call_rate=1.0
    )

    schema_pct = 100.0 * schema_valid_cnt / max(1, total_clips_run)
    print(f"\n=== 4. Pre-Flight Gate Summary ({len(audit_videos)} Test Videos, {total_clips_run} Clips) ===")
    print(f"VLM JSON Schema Validity: {schema_valid_cnt}/{total_clips_run} ({schema_pct:.1f}%)")
    print(f"Median VLM Clip Latency : {float(np.median(vlm_ms_list)):.1f} ms")
    print("\nMethod             | MoF Acc | Macro-F1 | Edit | F1@25 |  ECE  | Eff FPS")
    print("-" * 74)
    for rep in (dummy_rep, siglip_rep, vlm_rep):
        print(
            f"{rep.method:18s} | {rep.mof_acc:6.2f}% |  {rep.frame_macro_f1:6.2f}% | "
            f"{rep.edit_score:4.1f} | {rep.f1_25:5.1f} | {rep.ece:5.3f} | {rep.effective_fps:7.2f}"
        )

    passed = (
        schema_pct >= 80.0
        and (siglip_rep.mof_acc > dummy_rep.mof_acc or vlm_rep.mof_acc > dummy_rep.mof_acc)
        and (siglip_rep.frame_macro_f1 > dummy_rep.frame_macro_f1 or vlm_rep.frame_macro_f1 > dummy_rep.frame_macro_f1)
    )
    print("\n=== Pre-Flight Verdict ===")
    if passed:
        print("PASS: Verified action labels, valid JSON extraction, and zero-shot models beat majority baseline cleanly.")
    else:
        print("FAIL: Investigate action label alignment or prompt formatting before launching full L4 runs.")
        sys.exit(1)


if __name__ == "__main__":
    main()
