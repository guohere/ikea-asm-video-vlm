"""Stage 1: Extract/cache SigLIP 2 features and train Causal (Online) vs. Offline MS-TCN-lite."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sklearn.linear_model import LogisticRegression

from ikea_video_vlm.config import load_config
from ikea_video_vlm.data.ikea_asm import load_action_vocab, load_splits
from ikea_video_vlm.evaluation.temporal_metrics import evaluate_video_predictions
from ikea_video_vlm.models.siglip_extractor import (
    HFSigLIPFrameExtractor,
    MockSigLIPFrameExtractor,
    extract_or_load_video_features,
)
from ikea_video_vlm.training.train_tcn import (
    predict_tcn_sequence,
    save_tcn_checkpoint,
    train_ms_tcn,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(s)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: SigLIP 2 feature caching + Causal/Offline MS-TCN-lite.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["hf", "mock"], default="mock")
    parser.add_argument("--epochs", type=int, default=None, help="Override TCN training epochs.")
    parser.add_argument(
        "--dual-encoder",
        action="store_true",
        help="Concatenate DINOv2-base (75% workspace center-crop) + SigLIP 2 (OpenVLA-style dual encoder).",
    )
    parser.add_argument("--force-recompute", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.tcn.epochs = int(args.epochs)

    id2name, na_id = load_action_vocab(cfg.data.processed_dir)
    splits = load_splits(cfg.data.processed_dir)
    sorted_ids = sorted(id2name.keys())

    dinov2_id = "facebook/dinov2-base" if args.dual_encoder else None
    feat_cache_dir = (
        str(Path(cfg.data.features_dir) / "dual_siglip_dinov2")
        if args.dual_encoder
        else cfg.data.features_dir
    )
    extractor = (
        HFSigLIPFrameExtractor(
            model_id=cfg.models.siglip_model_id,
            dinov2_model_id=dinov2_id,
            workspace_crop_frac=0.75,
        )
        if args.backend == "hf"
        else MockSigLIPFrameExtractor()
    )

    print(
        f"Extracting/loading clean features (backend={args.backend}, "
        f"dual_encoder={args.dual_encoder}, cache={feat_cache_dir})..."
    )
    feats_by_split: dict[str, list[np.ndarray]] = {}
    zs_logits_by_split: dict[str, list[np.ndarray]] = {}
    siglip_ms_list: list[float] = []

    for split_name in ("train", "val", "test"):
        feats_by_split[split_name] = []
        zs_logits_by_split[split_name] = []
        for sample in splits[split_name]:
            out = extract_or_load_video_features(
                sample=sample,
                extractor=extractor,
                id2name=id2name,
                cache_dir=feat_cache_dir,
                pert_name="clean",
                pert_type="clean",
                seed=cfg.seed,
                force_recompute=args.force_recompute,
            )
            feats_by_split[split_name].append(out.embeddings)
            zs_logits_by_split[split_name].append(out.zero_shot_logits)
            siglip_ms_list.append(out.latency_ms_per_frame)

    mean_siglip_ms = float(np.mean(siglip_ms_list))
    train_labels = [s.frame_labels for s in splits["train"]]
    val_labels = [s.frame_labels for s in splits["val"]]
    test_labels = [s.frame_labels for s in splits["test"]]

    # 1. Dummy Majority Baseline
    majority_id = Counter(y for seq in train_labels for y in seq).most_common(1)[0][0]
    dummy_preds = [[majority_id] * len(seq) for seq in test_labels]
    dummy_rep = evaluate_video_predictions(
        "dummy_majority", test_labels, dummy_preds, None, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=9999.0
    )

    # 2. Frame-wise Zero-Shot SigLIP 2
    siglip_preds: list[list[int]] = []
    siglip_probs: list[np.ndarray] = []
    for z in zs_logits_by_split["test"]:
        p = _softmax(z)
        siglip_probs.append(p)
        siglip_preds.append([sorted_ids[int(i)] for i in np.argmax(p, axis=-1)])
    siglip_rep = evaluate_video_predictions(
        "siglip2_zero_shot",
        test_labels,
        siglip_preds,
        siglip_probs,
        id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=1000.0 / max(mean_siglip_ms, 1e-3),
    )

    # 2b. Frame-wise Supervised Linear Probe (isolates static visual separability vs. temporal modeling)
    X_tr = np.concatenate(feats_by_split["train"], axis=0)
    y_tr = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in train_labels], axis=0)
    X_te = np.concatenate(feats_by_split["test"], axis=0)
    lp_clf = LogisticRegression(C=0.5, max_iter=300)
    lp_clf.fit(X_tr, y_tr)
    lp_preds, lp_probs, pos = [], [], 0
    num_classes = len(sorted_ids)
    cls_to_col = {int(c): i for i, c in enumerate(lp_clf.classes_)}
    for seq in test_labels:
        n = len(seq)
        raw_p = lp_clf.predict_proba(X_te[pos : pos + n])
        full_p = np.zeros((n, num_classes), dtype=np.float32)
        for col_idx, cid in enumerate(sorted_ids):
            if cid in cls_to_col:
                full_p[:, col_idx] = raw_p[:, cls_to_col[cid]]
        lp_probs.append(full_p)
        lp_preds.append([sorted_ids[int(i)] for i in np.argmax(full_p, axis=-1)])
        pos += n
    lp_rep = evaluate_video_predictions(
        "vision_linear_probe",
        test_labels,
        lp_preds,
        lp_probs,
        id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=1000.0 / max(mean_siglip_ms + 0.05, 1e-3),
    )

    # 3. Causal MS-TCN-lite (Streaming Online — zero lookahead)
    print(f"Training Causal MS-TCN-lite ({cfg.tcn.epochs} epochs)...")
    causal_res = train_ms_tcn(
        train_embeddings=feats_by_split["train"],
        train_labels=train_labels,
        val_embeddings=feats_by_split["val"],
        val_labels=val_labels,
        id2name=id2name,
        cfg=cfg.tcn,
        causal=True,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        seed=cfg.seed,
    )
    causal_preds, causal_probs, causal_tcn_ms = [], [], []
    for emb in feats_by_split["test"]:
        _, p, ms = predict_tcn_sequence(causal_res.model, causal_res.scaler, emb)
        causal_probs.append(p)
        causal_preds.append([sorted_ids[int(i)] for i in np.argmax(p, axis=-1)])
        causal_tcn_ms.append(ms)
    causal_total_ms = mean_siglip_ms + float(np.mean(causal_tcn_ms))
    causal_rep = evaluate_video_predictions(
        "causal_ms_tcn",
        test_labels,
        causal_preds,
        causal_probs,
        id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=1000.0 / max(causal_total_ms, 1e-3),
        extra={
            "num_params": causal_res.num_params,
            "temperature": round(causal_res.temperature, 3),
            "siglip_ms_per_frame": round(mean_siglip_ms, 3),
            "tcn_ms_per_frame": round(float(np.mean(causal_tcn_ms)), 3),
        },
    )

    # 4. Offline Bidirectional MS-TCN-lite (Upper Bound)
    print(f"Training Offline Bidirectional MS-TCN-lite ({cfg.tcn.epochs} epochs)...")
    offline_res = train_ms_tcn(
        train_embeddings=feats_by_split["train"],
        train_labels=train_labels,
        val_embeddings=feats_by_split["val"],
        val_labels=val_labels,
        id2name=id2name,
        cfg=cfg.tcn,
        causal=False,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        seed=cfg.seed,
    )
    offline_preds, offline_probs, offline_tcn_ms = [], [], []
    for emb in feats_by_split["test"]:
        _, p, ms = predict_tcn_sequence(offline_res.model, offline_res.scaler, emb)
        offline_probs.append(p)
        offline_preds.append([sorted_ids[int(i)] for i in np.argmax(p, axis=-1)])
        offline_tcn_ms.append(ms)
    offline_total_ms = mean_siglip_ms + float(np.mean(offline_tcn_ms))
    offline_rep = evaluate_video_predictions(
        "offline_ms_tcn",
        test_labels,
        offline_preds,
        offline_probs,
        id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=1000.0 / max(offline_total_ms, 1e-3),
        extra={
            "num_params": offline_res.num_params,
            "temperature": round(offline_res.temperature, 3),
        },
    )

    results_dir = Path(cfg.outputs.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    save_tcn_checkpoint(
        results_dir / "causal_tcn.pt",
        causal_res.model,
        causal_res.scaler,
        id2name,
        extra={
            "siglip_ms_per_frame": mean_siglip_ms,
            "dual_encoder": bool(args.dual_encoder),
            "dinov2_model_id": dinov2_id,
            "features_dir": feat_cache_dir,
        },
    )
    save_tcn_checkpoint(
        results_dir / "offline_tcn.pt",
        offline_res.model,
        offline_res.scaler,
        id2name,
        extra={
            "siglip_ms_per_frame": mean_siglip_ms,
            "dual_encoder": bool(args.dual_encoder),
            "dinov2_model_id": dinov2_id,
            "features_dir": feat_cache_dir,
        },
    )

    payload = {
        "backend": args.backend,
        "dual_encoder": bool(args.dual_encoder),
        "mean_siglip_ms_per_frame": round(mean_siglip_ms, 3),
        "methods": [
            dummy_rep.to_dict(),
            siglip_rep.to_dict(),
            lp_rep.to_dict(),
            causal_rep.to_dict(),
            offline_rep.to_dict(),
        ],
        "sample_timelines": {
            "video_id": splits["test"][0].video_id,
            "gt": test_labels[0],
            "siglip2_zero_shot": siglip_preds[0],
            "causal_ms_tcn": causal_preds[0],
            "offline_ms_tcn": offline_preds[0],
        },
    }
    report_path = results_dir / "stage1_tcn_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Stage 1 Results (Clean Test Split) ===")
    print("Method             | MoF Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 | B-MAE(s) |  ECE  | Eff FPS")
    print("-" * 102)
    for r in (dummy_rep, siglip_rep, lp_rep, causal_rep, offline_rep):
        print(
            f"{r.method:18s} | {r.mof_acc:6.2f}% |  {r.frame_macro_f1:6.2f}% | "
            f"{r.edit_score:4.1f} | {r.f1_10:5.1f} | {r.f1_25:5.1f} | {r.f1_50:5.1f} | "
            f"{r.boundary_mae_sec:8.2f} | {r.ece:5.3f} | {r.effective_fps:7.1f}"
        )
    print(f"\nSaved Stage 1 report -> {report_path}")


if __name__ == "__main__":
    main()
