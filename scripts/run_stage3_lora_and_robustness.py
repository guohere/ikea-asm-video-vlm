"""Stage 3: Multi-Frame LoRA Fine-Tuning, Factory-Floor Robustness, & Unseen-Product Few-Shot Lab."""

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
    build_unseen_product_few_shot_splits,
    load_action_vocab,
    load_splits,
    load_video_frames,
)
from ikea_video_vlm.data.video_perturbations import apply_video_perturbation
from ikea_video_vlm.evaluation.plots import plot_robustness_and_fewshot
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
from ikea_video_vlm.models.video_vlm import MockVideoVLMEngine, QwenVideoVLMEngine
from ikea_video_vlm.training.train_tcn import (
    apply_frame_probe_weights,
    compute_oof_causal_tcn_predictions,
    compute_oof_probe_probabilities,
    finetune_tcn_few_shot,
    fit_frame_probe_weights,
    load_tcn_checkpoint,
    predict_tcn_sequence,
    train_ms_tcn,
)
from ikea_video_vlm.training.train_video_lora import train_video_vlm_lora


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3: Video LoRA training, factory robustness ablations, & unseen-product few-shot."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["hf", "mock"], default="mock")
    parser.add_argument("--train-lora", action="store_true", help="Train Qwen3-VL LoRA (HF GPU only).")
    parser.add_argument("--train-only", action="store_true", help="Stop right after LoRA training (skip robustness/few-shot).")
    parser.add_argument("--lora-dir", default=None, help="Override LoRA adapter output/load directory.")
    parser.add_argument(
        "--history-conditioned",
        action="store_true",
        help="Train & evaluate VLM with strictly causal System-1 past action history.",
    )
    parser.add_argument(
        "--oof-history",
        action="store_true",
        help="Use 5-fold video-grouped OOF Causal MS-TCN predictions (zero in-sample/GT leak) for training history.",
    )
    parser.add_argument(
        "--history-dropout",
        type=float,
        default=0.0,
        help="Scheduled-sampling dropout probability on causal history prompts during LoRA training (e.g. 0.30).",
    )
    parser.add_argument(
        "--decision-token-weight",
        type=float,
        default=1.0,
        help="Loss multiplier on the `action_id` decision token (e.g. 10.0 to fix JSON template loss dilution).",
    )
    parser.add_argument(
        "--action-name-token-weight",
        type=float,
        default=1.0,
        help="Loss multiplier on `action_name` tokens (e.g. 3.0).",
    )
    parser.add_argument(
        "--adapt-vision-projector",
        action="store_true",
        help="Include vision-language merger linear layers in LoRA target modules.",
    )
    parser.add_argument("--max-rob-videos", type=int, default=6, help="Videos per perturbation stress test.")
    parser.add_argument("--unseen-product", default=None, help="Override held-out unseen product for few-shot.")
    parser.add_argument("--tcn-epochs", type=int, default=None, help="Override few-shot base TCN epochs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.tcn_epochs is not None:
        cfg.tcn.epochs = int(args.tcn_epochs)

    id2name, na_id = load_action_vocab(cfg.data.processed_dir)
    splits = load_splits(cfg.data.processed_dir)
    sorted_ids = sorted(id2name.keys())
    id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}

    results_dir = Path(cfg.outputs.results_dir)
    plots_dir = Path(cfg.outputs.plots_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    causal_model, causal_scaler, causal_extra = load_tcn_checkpoint(results_dir / "causal_tcn.pt")
    siglip_ms = float(causal_extra.get("siglip_ms_per_frame", 8.5))
    dinov2_id = causal_extra.get("dinov2_model_id")
    probe_weights = causal_extra.get("probe_weights")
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

    lora_out_dir = args.lora_dir or (
        "outputs/lora_adapter_hw"
        if (args.history_conditioned or args.decision_token_weight > 1.001)
        else cfg.lora.output_dir
    )

    lora_summary = None
    if args.train_lora:
        if args.backend != "hf":
            print("Skipping real LoRA fine-tuning under --backend mock (using simulated LoRA engine).")
        else:
            sys1_preds_by_video: dict[str, list[int]] | None = None
            if args.history_conditioned:
                train_feats = [
                    extract_or_load_video_features(
                        sample=s,
                        extractor=extractor,
                        id2name=id2name,
                        cache_dir=cfg.data.features_dir,
                        pert_name="clean",
                        pert_type="clean",
                        seed=cfg.seed,
                    )
                    for s in splits["train"]
                ]
                val_feats = [
                    extract_or_load_video_features(
                        sample=s,
                        extractor=extractor,
                        id2name=id2name,
                        cache_dir=cfg.data.features_dir,
                        pert_name="clean",
                        pert_type="clean",
                        seed=cfg.seed,
                    )
                    for s in splits["val"]
                ]

                sys1_preds_by_video = {}
                # Measure in-sample train MoF for transparent exposure-bias comparison
                insample_preds = []
                for s, feat in zip(splits["train"], train_feats):
                    _, pr, _ = predict_tcn_sequence(
                        causal_model, causal_scaler, feat.embeddings, probe_weights=probe_weights
                    )
                    insample_preds.append([sorted_ids[int(i)] for i in np.argmax(pr, axis=-1)])
                insample_correct = sum(
                    sum(int(a == b) for a, b in zip(s.frame_labels, p))
                    for s, p in zip(splits["train"], insample_preds)
                )
                insample_total = max(1, sum(len(s.frame_labels) for s in splits["train"]))
                insample_mof = 100.0 * insample_correct / insample_total

                if args.oof_history:
                    print(
                        "Computing 5-fold video-grouped OOF Causal MS-TCN predictions on train "
                        "(eliminating in-sample System-1 exposure bias)..."
                    )
                    oof_train_preds, oof_mof = compute_oof_causal_tcn_predictions(
                        train_embeddings=[f.embeddings for f in train_feats],
                        train_labels=[s.frame_labels for s in splits["train"]],
                        id2name=id2name,
                        cfg=cfg.tcn,
                        n_folds=5,
                        fps=cfg.data.sample_fps,
                        na_id=na_id,
                        seed=cfg.seed,
                    )
                    print(
                        f"  Train Causal TCN MoF: in-sample={insample_mof:.2f}% vs. "
                        f"5-fold OOF={oof_mof:.2f}% (matches unseen test noise distribution)"
                    )
                    for s, p in zip(splits["train"], oof_train_preds):
                        sys1_preds_by_video[s.video_id] = p
                else:
                    print(
                        f"Computing in-sample Causal System-1 predictions on train (MoF={insample_mof:.2f}%)..."
                    )
                    for s, p in zip(splits["train"], insample_preds):
                        sys1_preds_by_video[s.video_id] = p

                # Validation split is already out-of-sample for the full causal_model
                for s, feat in zip(splits["val"], val_feats):
                    _, pr, _ = predict_tcn_sequence(
                        causal_model, causal_scaler, feat.embeddings, probe_weights=probe_weights
                    )
                    sys1_preds_by_video[s.video_id] = [
                        sorted_ids[int(i)] for i in np.argmax(pr, axis=-1)
                    ]

            print(
                f"Starting multi-frame Qwen3-VL LoRA fine-tuning -> {lora_out_dir} "
                f"(history={args.history_conditioned}, oof_history={args.oof_history}, "
                f"history_dropout={args.history_dropout}, decision_w={args.decision_token_weight}, "
                f"adapt_projector={args.adapt_vision_projector})..."
            )
            lora_summary = train_video_vlm_lora(
                train_samples=splits["train"],
                val_samples=splits["val"],
                id2name=id2name,
                cfg=cfg,
                history_conditioning=args.history_conditioned,
                decision_token_weight=args.decision_token_weight,
                action_name_token_weight=args.action_name_token_weight,
                adapt_vision_projector=args.adapt_vision_projector,
                system1_preds_by_video=sys1_preds_by_video,
                history_dropout_prob=args.history_dropout,
                use_gt_history_fallback=(not args.oof_history),
                output_dir_override=lora_out_dir,
            )
            print(f"LoRA training finished: {json.dumps(lora_summary, indent=2)}")
            if args.train_only:
                return

    if args.backend == "hf":
        zs_vlm = QwenVideoVLMEngine(
            model_id=cfg.models.vlm_model_id,
            dtype=cfg.models.dtype,
            image_min_pixels=cfg.models.image_min_pixels,
            image_max_pixels=cfg.models.image_max_pixels,
            max_new_tokens=cfg.models.max_new_tokens,
        )
        lora_dir = Path(lora_out_dir)
        lora_vlm = (
            QwenVideoVLMEngine(
                model_id=cfg.models.vlm_model_id,
                lora_adapter_dir=str(lora_dir),
                dtype=cfg.models.dtype,
                image_min_pixels=cfg.models.image_min_pixels,
                image_max_pixels=cfg.models.image_max_pixels,
                max_new_tokens=cfg.models.max_new_tokens,
                merge_lora=True,
            )
            if lora_dir.exists()
            else None
        )
    else:
        zs_vlm = MockVideoVLMEngine(mode="zero_shot", seed=cfg.seed)
        lora_vlm = MockVideoVLMEngine(mode="lora", seed=cfg.seed)

    def _load_or_default_calibrator(mode: str) -> HybridFusionCalibrator:
        p = results_dir / f"hybrid_calibrator_{mode}.json"
        if p.exists():
            return HybridFusionCalibrator.from_dict(json.loads(p.read_text(encoding="utf-8")))
        return HybridFusionCalibrator(vlm_temperature=1.5, alpha_vlm=cfg.hybrid.fusion_alpha_vlm)

    zs_cal = _load_or_default_calibrator("zero_shot")
    lora_cal = _load_or_default_calibrator("hw_lora" if args.history_conditioned else "lora")

    # --- Part A: Factory-Floor Video Perturbation Robustness ---
    rob_videos = splits["test"][: max(1, min(args.max_rob_videos, len(splits["test"])))]
    gt_rob = [v.frame_labels for v in rob_videos]
    robustness_rows = []

    print(f"\n=== Part A: Factory-Floor Perturbation Robustness ({len(rob_videos)} Test Videos) ===")
    for p_spec in cfg.robustness.perturbations:
        tcn_preds, tcn_probs = [], []
        hyb_zs_preds, hyb_zs_probs, hyb_zs_fps = [], [], []
        hyb_lora_preds, hyb_lora_probs, hyb_lora_fps = [], [], []

        for v_idx, sample in enumerate(rob_videos):
            feat = extract_or_load_video_features(
                sample=sample,
                extractor=extractor,
                id2name=id2name,
                cache_dir=cfg.data.features_dir,
                pert_name=p_spec.name,
                pert_type=p_spec.type,
                pert_params=p_spec.params,
                seed=cfg.seed + v_idx,
            )
            cal_logits, probs, tcn_ms = predict_tcn_sequence(
                causal_model, causal_scaler, feat.embeddings, probe_weights=probe_weights
            )
            tcn_preds.append([sorted_ids[int(i)] for i in np.argmax(probs, axis=-1)])
            tcn_probs.append(probs)

            raw_frames = load_video_frames(sample)
            pert_frames = apply_video_perturbation(
                raw_frames, pert_type=p_spec.type, params=p_spec.params, seed=cfg.seed + v_idx
            )

            out_zs = run_hybrid_entropy_gating(
                sample=sample,
                frames=pert_frames,
                tcn_calibrated_logits=cal_logits,
                tcn_ms_per_frame=siglip_ms + tcn_ms,
                vlm_engine=zs_vlm,
                id2name=id2name,
                vlm_budget=0.25,
                fusion_alpha_vlm=cfg.hybrid.fusion_alpha_vlm,
                clip_seconds=cfg.data.clip_seconds,
                clip_stride_seconds=cfg.data.clip_stride_seconds,
                calibrator=zs_cal,
            )
            hyb_zs_preds.append(out_zs.pred_labels)
            hyb_zs_probs.append(out_zs.pred_probs)
            hyb_zs_fps.append(out_zs.effective_fps)

            if lora_vlm is not None:
                out_lora = run_hybrid_entropy_gating(
                    sample=sample,
                    frames=pert_frames,
                    tcn_calibrated_logits=cal_logits,
                    tcn_ms_per_frame=siglip_ms + tcn_ms,
                    vlm_engine=lora_vlm,
                    id2name=id2name,
                    vlm_budget=0.25,
                    fusion_alpha_vlm=cfg.hybrid.fusion_alpha_vlm,
                    clip_seconds=cfg.data.clip_seconds,
                    clip_stride_seconds=cfg.data.clip_stride_seconds,
                    calibrator=lora_cal,
                    history_conditioning=args.history_conditioned,
                )
                hyb_lora_preds.append(out_lora.pred_labels)
                hyb_lora_probs.append(out_lora.pred_probs)
                hyb_lora_fps.append(out_lora.effective_fps)

        eval_pairs = [
            ("causal_ms_tcn", tcn_preds, tcn_probs, 1000.0 / max(siglip_ms + 0.2, 1e-3), 0.0),
            ("hybrid_25_zs", hyb_zs_preds, hyb_zs_probs, float(np.mean(hyb_zs_fps)), 0.25),
        ]
        if lora_vlm is not None:
            eval_pairs.append(
                ("hybrid_25_lora", hyb_lora_preds, hyb_lora_probs, float(np.mean(hyb_lora_fps)), 0.25)
            )

        for m_name, m_preds, m_probs, m_fps, m_rate in eval_pairs:
            rep = evaluate_video_predictions(
                method=m_name,
                gt_labels_per_video=gt_rob,
                pred_labels_per_video=m_preds,
                pred_probs_per_video=m_probs,
                id2name=id2name,
                fps=cfg.data.sample_fps,
                na_id=na_id,
                effective_fps=m_fps,
                vlm_call_rate=m_rate,
            )
            row = rep.to_dict()
            row["perturbation"] = p_spec.name
            robustness_rows.append(row)

    print("Method          | Perturbation     | MoF Acc | Edit | F1@25 |  ECE")
    print("-" * 70)
    for row in robustness_rows:
        print(
            f"{row['method']:15s} | {row['perturbation']:16s} | {row['mof_acc']:6.2f}% | "
            f"{row['edit_score']:4.1f} | {row['f1_25']:5.1f} | {row['ece']:5.3f}"
        )

    # --- Part B: Unseen-Product (New Station) Few-Shot Adaptation ---
    all_samples = splits["train"] + splits["val"] + splits["test"]
    fewshot_rows = []
    products_present = sorted({s.product for s in all_samples})
    target_unseen = args.unseen_product or cfg.data.unseen_product
    unseen_prod = (
        target_unseen
        if target_unseen in products_present
        else products_present[-1]
    )

    print(f"\n=== Part B: Unseen-Product Few-Shot Adaptation (Held-Out: {unseen_prod}) ===")
    fs_split = build_unseen_product_few_shot_splits(
        all_samples=all_samples,
        unseen_product=unseen_prod,
        k_shots_grid=cfg.data.few_shot_k_grid,
        seed=cfg.seed,
    )

    def _get_embs(vlist):
        return [
            extract_or_load_video_features(
                sample=s,
                extractor=extractor,
                id2name=id2name,
                cache_dir=cfg.data.features_dir,
                pert_name="clean",
                pert_type="clean",
                seed=cfg.seed,
            ).embeddings
            for s in vlist
        ]

    base_train_vids = fs_split["base_train_videos"]
    support_vids = fs_split["support_videos"]
    unseen_test_vids = fs_split["unseen_test_videos"]

    # Hold out 20% of base_train_vids as internal val for the base (zero-shot unseen product) TCN
    n_bval = max(1, len(base_train_vids) // 5)
    b_val_vids = base_train_vids[:n_bval]
    b_trn_vids = base_train_vids[n_bval:]

    b_trn_embs = _get_embs(b_trn_vids)
    b_val_embs = _get_embs(b_val_vids)
    b_trn_idx_lbls = [[id_to_idx[y] for y in s.frame_labels] for s in b_trn_vids]
    oof_b_trn, base_probe_w = compute_oof_probe_probabilities(
        b_trn_embs, b_trn_idx_lbls, num_classes=len(sorted_ids), n_folds=5, C=0.5
    )
    b_val_probs = [apply_frame_probe_weights(base_probe_w, e) for e in b_val_embs]

    base_tcn_res = train_ms_tcn(
        train_embeddings=oof_b_trn,
        train_labels=[s.frame_labels for s in b_trn_vids],
        val_embeddings=b_val_probs,
        val_labels=[s.frame_labels for s in b_val_vids],
        id2name=id2name,
        cfg=cfg.tcn,
        causal=True,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        seed=cfg.seed,
    )

    support_embs = _get_embs(support_vids)
    unseen_test_embs = _get_embs(unseen_test_vids)
    unseen_test_gt = [s.frame_labels for s in unseen_test_vids]

    for k in cfg.data.few_shot_k_grid:
        k_clips = fs_split["few_shot_clips"][int(k)]
        masked_by_vid = {s.video_id: [-100] * s.num_frames for s in support_vids}
        vid_lookup = {s.video_id: s for s in support_vids}
        extra_sup_embs: list[np.ndarray] = []
        extra_sup_lbls: list[list[int]] = []
        for c in k_clips:
            vid = vid_lookup[c["video_id"]]
            s_idx = support_vids.index(vid)
            e_frame = min(c["end_frame"], vid.num_frames)
            for t in range(c["start_frame"], e_frame):
                masked_by_vid[c["video_id"]][t] = id_to_idx[vid.frame_labels[t]]
            extra_sup_embs.append(support_embs[s_idx][c["start_frame"] : e_frame])
            extra_sup_lbls.append([id_to_idx[y] for y in vid.frame_labels[c["start_frame"] : e_frame]])

        if int(k) == 0:
            cur_probe_w = base_probe_w
            adapted_model = base_tcn_res.model
        else:
            # Adapt frame probe with gentle upweighting on the K new-product clips + L2-SP anchored TCN update
            base_sw = [np.ones(len(seq), dtype=np.float32) for seq in b_trn_idx_lbls]
            sup_sw = [np.full(len(seq), 3.0, dtype=np.float32) for seq in extra_sup_lbls]
            cur_probe_w = fit_frame_probe_weights(
                b_trn_embs + extra_sup_embs,
                b_trn_idx_lbls + extra_sup_lbls,
                num_classes=len(sorted_ids),
                C=0.5,
                sample_weights_list=base_sw + sup_sw,
            )
            sup_probs = [apply_frame_probe_weights(cur_probe_w, e) for e in support_embs]
            adapted_model = finetune_tcn_few_shot(
                base_model=base_tcn_res.model,
                support_embeddings=sup_probs,
                support_masked_labels=[masked_by_vid[s.video_id] for s in support_vids],
                epochs=6,
                lr=1e-4,
                tmse_weight=cfg.tcn.tmse_weight,
                l2_anchor_weight=0.05,
                seed=cfg.seed,
            )

        u_preds, u_probs = [], []
        for emb in unseen_test_embs:
            _, p, _ = predict_tcn_sequence(
                adapted_model, base_tcn_res.scaler, emb, probe_weights=cur_probe_w
            )
            u_probs.append(p)
            u_preds.append([sorted_ids[int(i)] for i in np.argmax(p, axis=-1)])

        rep = evaluate_video_predictions(
            method=f"causal_tcn_k{k}",
            gt_labels_per_video=unseen_test_gt,
            pred_labels_per_video=u_preds,
            pred_probs_per_video=u_probs,
            id2name=id2name,
            fps=cfg.data.sample_fps,
            na_id=na_id,
            effective_fps=1000.0 / max(siglip_ms + 0.2, 1e-3),
        )
        row = rep.to_dict()
        row["k_shots"] = int(k)
        row["unseen_product"] = unseen_prod
        row["actual_support_clips"] = len(k_clips)
        fewshot_rows.append(row)

    print("K-Shots | Clips Used | MoF Acc | Macro-F1 | Edit | F1@25")
    print("-" * 58)
    for row in fewshot_rows:
        print(
            f"  K={row['k_shots']:2d}  | {row['actual_support_clips']:10d} | "
            f"{row['mof_acc']:6.2f}% |  {row['frame_macro_f1']:6.2f}% | "
            f"{row['edit_score']:4.1f} | {row['f1_25']:5.1f}"
        )

    rob_plot = plot_robustness_and_fewshot(
        robustness_rows=robustness_rows,
        fewshot_rows=fewshot_rows,
        output_path=plots_dir / "robustness_and_fewshot.png",
    )

    out_payload = {
        "backend": args.backend,
        "lora_summary": lora_summary,
        "robustness": robustness_rows,
        "few_shot": fewshot_rows,
        "plot": str(rob_plot),
    }
    report_path = results_dir / "stage3_robustness_fewshot.json"
    report_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3 report -> {report_path}")
    print(f"Saved Stage 3 plot   -> {rob_plot}")


if __name__ == "__main__":
    main()
