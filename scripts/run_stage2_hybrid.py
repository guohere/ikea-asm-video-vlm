"""Stage 2: Calibrated Entropy-Gated System-1 (Causal TCN) + System-2 (Qwen3-VL-4B) Pareto Sweep."""

from __future__ import annotations

import argparse
import json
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
from ikea_video_vlm.evaluation.plots import (
    plot_action_gantt_comparison,
    plot_pareto_f1_vs_fps,
)
from ikea_video_vlm.evaluation.temporal_metrics import evaluate_video_predictions
from ikea_video_vlm.models.hybrid_gating import (
    HybridFusionCalibrator,
    run_hybrid_entropy_gating,
)
from ikea_video_vlm.models.siglip_extractor import (
    HFSigLIPFrameExtractor,
    MockSigLIPFrameExtractor,
    extract_or_load_video_features,
)
from ikea_video_vlm.models.video_vlm import (
    ClipPrediction,
    MockVideoVLMEngine,
    QwenVideoVLMEngine,
    format_causal_history_summary,
)
from ikea_video_vlm.training.train_tcn import load_tcn_checkpoint, predict_tcn_sequence


def fit_val_calibrator(
    val_videos,
    extractor,
    causal_model,
    causal_scaler,
    vlm_engine,
    id2name: dict[int, str],
    cfg,
    probe_weights=None,
    history_conditioning: bool = False,
) -> HybridFusionCalibrator:
    """Fit VLM temperature T_vlm + logarithmic opinion pool weight alpha_vlm on val split."""
    sorted_ids = sorted(id2name.keys())
    id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}
    num_classes = len(sorted_ids)

    tcn_val_list: list[np.ndarray] = []
    vlm_val_list: list[np.ndarray] = []
    y_val_list: list[np.ndarray] = []

    capped_val = val_videos[: max(1, min(len(val_videos), cfg.hybrid.max_val_calibration_videos))]
    print(f"Fitting HybridFusionCalibrator (T_vlm + alpha_vlm) on {len(capped_val)} validation videos...")
    for sample in capped_val:
        feat = extract_or_load_video_features(
            sample=sample,
            extractor=extractor,
            id2name=id2name,
            cache_dir=cfg.data.features_dir,
            pert_name="clean",
            pert_type="clean",
            seed=cfg.seed,
        )
        cal_logits, cal_probs, _ = predict_tcn_sequence(
            causal_model, causal_scaler, feat.embeddings, probe_weights=probe_weights
        )
        tcn_pred_labels = [sorted_ids[int(i)] for i in np.argmax(cal_probs, axis=-1)]
        frames = load_video_frames(sample)
        windows = extract_clip_windows(
            sample,
            clip_seconds=cfg.data.clip_seconds,
            stride_seconds=cfg.data.clip_stride_seconds,
            num_frames_per_clip=8,
        )
        v_sum = np.zeros((sample.num_frames, num_classes), dtype=np.float32)
        v_cnt = np.zeros((sample.num_frames, 1), dtype=np.float32)
        for w in windows:
            clip_frames = [frames[min(i, len(frames) - 1)] for i in w.frame_indices]
            causal_hist = (
                format_causal_history_summary(
                    past_frame_labels=tcn_pred_labels[: w.start_frame],
                    id2name=id2name,
                    fps=sample.fps,
                    max_segments=6,
                )
                if history_conditioning
                else None
            )
            p = vlm_engine.predict_clip(
                clip_frames, id2name=id2name, causal_history=causal_hist
            )
            v_sum[w.start_frame : w.end_frame] += p.class_logits[None, :]
            v_cnt[w.start_frame : w.end_frame] += 1.0

        valid_mask = v_cnt[:, 0] > 0
        if np.any(valid_mask):
            tcn_val_list.append(cal_logits[valid_mask])
            vlm_val_list.append(v_sum[valid_mask] / v_cnt[valid_mask])
            y_idx = np.asarray([id_to_idx[y] for y in sample.frame_labels], dtype=np.int64)
            y_val_list.append(y_idx[valid_mask])

    calibrator = HybridFusionCalibrator(vlm_temperature=1.0, alpha_vlm=cfg.hybrid.fusion_alpha_vlm)
    if tcn_val_list:
        calibrator.fit(
            tcn_cal_logits=np.concatenate(tcn_val_list, axis=0),
            vlm_raw_logits=np.concatenate(vlm_val_list, axis=0),
            y_true=np.concatenate(y_val_list, axis=0),
        )
    return calibrator


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Calibrated Entropy-Gated Hybrid Pareto Sweep.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["hf", "mock"], default="mock")
    parser.add_argument("--vlm-mode", choices=["zero_shot", "lora"], default="zero_shot")
    parser.add_argument("--lora-dir", default=None, help="LoRA adapter dir when --vlm-mode lora.")
    parser.add_argument(
        "--history-conditioned",
        action="store_true",
        help="Inject strictly causal System-1 past action history into System-2 VLM prompt.",
    )
    parser.add_argument("--tag", default=None, help="Optional output tag (e.g. hw_lora) for report filenames.")
    parser.add_argument("--max-test-videos", type=int, default=None, help="Optional cap on test videos for L4 time budget.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    id2name, na_id = load_action_vocab(cfg.data.processed_dir)
    splits = load_splits(cfg.data.processed_dir)
    results_dir = Path(cfg.outputs.results_dir)
    plots_dir = Path(cfg.outputs.plots_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    causal_model, causal_scaler, causal_extra = load_tcn_checkpoint(results_dir / "causal_tcn.pt")
    offline_model, offline_scaler, offline_extra = load_tcn_checkpoint(results_dir / "offline_tcn.pt")
    siglip_ms = float(causal_extra.get("siglip_ms_per_frame", 8.5))
    dinov2_id = causal_extra.get("dinov2_model_id")
    probe_weights = causal_extra.get("probe_weights")
    offline_probe_weights = offline_extra.get("probe_weights", probe_weights)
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
    if args.backend == "hf":
        lora_dir = (args.lora_dir or cfg.lora.output_dir) if args.vlm_mode == "lora" else None
        vlm_engine = QwenVideoVLMEngine(
            model_id=cfg.models.vlm_model_id,
            lora_adapter_dir=lora_dir,
            dtype=cfg.models.dtype,
            image_min_pixels=cfg.models.image_min_pixels,
            image_max_pixels=cfg.models.image_max_pixels,
            max_new_tokens=cfg.models.max_new_tokens,
            merge_lora=True,
        )
    else:
        vlm_engine = MockVideoVLMEngine(mode=args.vlm_mode, seed=cfg.seed)

    run_tag = args.tag or (f"hw_{args.vlm_mode}" if args.history_conditioned else args.vlm_mode)
    if cfg.hybrid.fit_calibrator_on_val and splits["val"]:
        calibrator = fit_val_calibrator(
            val_videos=splits["val"],
            extractor=extractor,
            causal_model=causal_model,
            causal_scaler=causal_scaler,
            vlm_engine=vlm_engine,
            id2name=id2name,
            cfg=cfg,
            probe_weights=probe_weights,
            history_conditioning=args.history_conditioned,
        )
    else:
        calibrator = HybridFusionCalibrator(vlm_temperature=1.0, alpha_vlm=cfg.hybrid.fusion_alpha_vlm)

    cal_path = results_dir / f"hybrid_calibrator_{run_tag}.json"
    cal_path.write_text(json.dumps(calibrator.to_dict(), indent=2), encoding="utf-8")
    print(
        f"Calibrator saved -> {cal_path} | T_vlm={calibrator.vlm_temperature:.3f}, "
        f"alpha_vlm={calibrator.alpha_vlm:.3f} | "
        f"val_NLL: TCN={calibrator.val_nll_tcn}, VLM_raw={calibrator.val_nll_vlm_raw}, "
        f"VLM_cal={calibrator.val_nll_vlm_cal}, Fused={calibrator.val_nll_fused}"
    )

    test_videos = splits["test"]
    if args.max_test_videos is not None:
        test_videos = test_videos[: args.max_test_videos]

    print(
        f"Running Stage 2 Pareto sweep across {len(test_videos)} test videos "
        f"(backend={args.backend}, vlm_mode={args.vlm_mode})..."
    )

    per_video_cache = []
    schema_valid_total = 0
    clips_total = 0

    for idx, sample in enumerate(test_videos, start=1):
        feat = extract_or_load_video_features(
            sample=sample,
            extractor=extractor,
            id2name=id2name,
            cache_dir=cfg.data.features_dir,
            pert_name="clean",
            pert_type="clean",
            seed=cfg.seed,
        )
        cal_logits, cal_probs, tcn_ms = predict_tcn_sequence(
            causal_model, causal_scaler, feat.embeddings, probe_weights=probe_weights
        )
        sorted_ids = sorted(id2name.keys())
        tcn_pred_labels = [sorted_ids[int(i)] for i in np.argmax(cal_probs, axis=-1)]
        _, off_probs, _ = predict_tcn_sequence(
            offline_model, offline_scaler, feat.embeddings, probe_weights=offline_probe_weights
        )
        frames = load_video_frames(sample)
        windows = extract_clip_windows(
            sample,
            clip_seconds=cfg.data.clip_seconds,
            stride_seconds=cfg.data.clip_stride_seconds,
            num_frames_per_clip=8,
        )
        vlm_preds: dict[int, ClipPrediction] = {}
        for w in windows:
            clip_frames = [frames[min(i, len(frames) - 1)] for i in w.frame_indices]
            causal_hist = (
                format_causal_history_summary(
                    past_frame_labels=tcn_pred_labels[: w.start_frame],
                    id2name=id2name,
                    fps=sample.fps,
                    max_segments=6,
                )
                if args.history_conditioned
                else None
            )
            p = vlm_engine.predict_clip(
                clip_frames, id2name=id2name, causal_history=causal_hist
            )
            vlm_preds[w.window_idx] = p
            clips_total += 1
            if p.schema_valid:
                schema_valid_total += 1

        per_video_cache.append(
            {
                "sample": sample,
                "frames": frames,
                "cal_logits": cal_logits,
                "tcn_total_ms_per_frame": siglip_ms + tcn_ms,
                "offline_preds": [sorted(id2name.keys())[int(i)] for i in np.argmax(off_probs, axis=-1)],
                "offline_probs": off_probs,
                "vlm_preds": vlm_preds,
            }
        )
        if idx % 5 == 0 or idx == len(test_videos):
            print(f"  [{idx}/{len(test_videos)}] videos evaluated ({clips_total} VLM clips)")

    gt_seqs = [item["sample"].frame_labels for item in per_video_cache]
    offline_rep = evaluate_video_predictions(
        "offline_ms_tcn",
        gt_seqs,
        [item["offline_preds"] for item in per_video_cache],
        [item["offline_probs"] for item in per_video_cache],
        id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=1000.0 / max(siglip_ms + 0.2, 1e-3),
    )

    pareto_reports = []
    gantt_timelines: dict[str, list[int]] = {"Ground Truth": list(gt_seqs[0])}
    gantt_escalated_frames: list[int] = []

    for budget in cfg.hybrid.vlm_budget_grid:
        pred_seqs = []
        pred_probs = []
        total_frames = 0
        total_wall_ms = 0.0
        total_vlm_calls = 0
        total_windows = 0

        for v_idx, item in enumerate(per_video_cache):
            out = run_hybrid_entropy_gating(
                sample=item["sample"],
                frames=item["frames"],
                tcn_calibrated_logits=item["cal_logits"],
                tcn_ms_per_frame=item["tcn_total_ms_per_frame"],
                vlm_engine=vlm_engine,
                id2name=id2name,
                vlm_budget=budget,
                fusion_alpha_vlm=cfg.hybrid.fusion_alpha_vlm,
                clip_seconds=cfg.data.clip_seconds,
                clip_stride_seconds=cfg.data.clip_stride_seconds,
                precomputed_vlm_preds=item["vlm_preds"],
                calibrator=calibrator,
            )
            pred_seqs.append(out.pred_labels)
            pred_probs.append(out.pred_probs)
            total_frames += len(out.pred_labels)
            total_wall_ms += out.total_wall_ms
            total_vlm_calls += out.vlm_calls
            total_windows += out.total_windows

            if v_idx == 0:
                if abs(budget - 0.0) < 1e-6:
                    gantt_timelines["Causal MS-TCN (0% VLM)"] = out.pred_labels
                elif abs(budget - 0.25) < 1e-6:
                    gantt_timelines[f"Hybrid 25% ({args.vlm_mode})"] = out.pred_labels
                    gantt_escalated_frames = out.escalated_frames
                elif abs(budget - 1.0) < 1e-6:
                    gantt_timelines[f"Calibrated Fusion 100% ({args.vlm_mode})"] = out.pred_labels

        eff_fps = float(total_frames) / max(total_wall_ms / 1000.0, 1e-6)
        call_rate = float(total_vlm_calls) / max(1, total_windows)
        rep = evaluate_video_predictions(
            method=f"hybrid_{args.vlm_mode}_b{int(round(budget * 100)):03d}",
            gt_labels_per_video=gt_seqs,
            pred_labels_per_video=pred_seqs,
            pred_probs_per_video=pred_probs,
            id2name=id2name,
            fps=cfg.data.sample_fps,
            na_id=na_id,
            effective_fps=eff_fps,
            vlm_call_rate=call_rate,
            extra={"budget": budget, "vlm_mode": args.vlm_mode},
        )
        pareto_reports.append(rep.to_dict())

    # Also evaluate standalone Temperature-Scaled VLM-only (alpha=1.0, 100% clips) for transparent comparison
    vlm_only_preds, vlm_only_probs = [], []
    vo_frames, vo_wall_ms = 0, 0.0
    for item in per_video_cache:
        out = run_hybrid_entropy_gating(
            sample=item["sample"],
            frames=item["frames"],
            tcn_calibrated_logits=item["cal_logits"],
            tcn_ms_per_frame=0.0,
            vlm_engine=vlm_engine,
            id2name=id2name,
            vlm_budget=1.0,
            clip_seconds=cfg.data.clip_seconds,
            clip_stride_seconds=cfg.data.clip_stride_seconds,
            precomputed_vlm_preds=item["vlm_preds"],
            calibrator=calibrator,
            alpha_override=1.0,
        )
        vlm_only_preds.append(out.pred_labels)
        vlm_only_probs.append(out.pred_probs)
        vo_frames += len(out.pred_labels)
        vo_wall_ms += out.total_wall_ms

    vlm_only_rep = evaluate_video_predictions(
        method=f"vlm_only_{args.vlm_mode}",
        gt_labels_per_video=gt_seqs,
        pred_labels_per_video=vlm_only_preds,
        pred_probs_per_video=vlm_only_probs,
        id2name=id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=float(vo_frames) / max(vo_wall_ms / 1000.0, 1e-6),
        vlm_call_rate=1.0,
        extra={"vlm_mode": args.vlm_mode},
    )

    gantt_timelines["Offline Bidirectional TCN"] = per_video_cache[0]["offline_preds"]

    gantt_path = plot_action_gantt_comparison(
        video_id=per_video_cache[0]["sample"].video_id,
        timelines=gantt_timelines,
        id2name=id2name,
        fps=cfg.data.sample_fps,
        output_path=plots_dir / "timeline_gantt.png",
        na_id=na_id,
        escalated_frames=gantt_escalated_frames,
    )
    pareto_path = plot_pareto_f1_vs_fps(
        pareto_rows=pareto_reports,
        output_path=plots_dir / "pareto_f1_vs_fps.png",
        offline_reference=offline_rep.to_dict(),
    )

    out_payload = {
        "backend": args.backend,
        "vlm_model_id": cfg.models.vlm_model_id,
        "vlm_mode": run_tag,
        "history_conditioned": bool(args.history_conditioned),
        "calibrator": calibrator.to_dict(),
        "num_test_videos": len(test_videos),
        "vlm_schema_validity_pct": round(100.0 * schema_valid_total / max(1, clips_total), 2),
        "offline_reference": offline_rep.to_dict(),
        "vlm_only_reference": vlm_only_rep.to_dict(),
        "pareto": pareto_reports,
        "plots": {"gantt": str(gantt_path), "pareto": str(pareto_path)},
    }
    report_path = results_dir / f"stage2_hybrid_{run_tag}_report.json"
    report_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    (results_dir / "stage2_hybrid_report.json").write_text(
        json.dumps(out_payload, indent=2), encoding="utf-8"
    )

    print(f"\n=== Stage 2 Calibrated Pareto Sweep (VLM Mode: {args.vlm_mode} | Schema Valid: {out_payload['vlm_schema_validity_pct']}%) ===")
    print("Method                   | VLM%  | MoF Acc | Macro-F1 | Edit | F1@25 |  ECE  | Eff FPS")
    print("-" * 88)
    for row in pareto_reports + [vlm_only_rep.to_dict()]:
        print(
            f"{row['method']:24s} | {row['vlm_call_rate']*100:4.0f}% | {row['mof_acc']:6.2f}% | "
            f" {row['frame_macro_f1']:6.2f}% | {row['edit_score']:4.1f} | {row['f1_25']:5.1f} | "
            f"{row['ece']:5.3f} | {row['effective_fps']:7.2f}"
        )
    print(f"\nSaved report -> {report_path}")
    print(f"Saved plots  -> {gantt_path}, {pareto_path}")


if __name__ == "__main__":
    main()
