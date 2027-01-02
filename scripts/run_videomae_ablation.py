"""Stage 4: Video-Native Motion Backbone (VideoMAE-base-SSv2) — Frozen vs. End-to-End Fine-Tuning & Tri-Modal Fusion.

Tests two high-leverage axes on the exact same Assembly101 splits (train=28, val=8, test=14):
  1. Video-native spatiotemporal motion features (`MCG-NJU/videomae-base-finetuned-ssv2`,
     pretrained on 220k Something-Something V2 hand-object manipulation videos) using strictly
     causal 16-frame clips `[t-15 .. t]` (zero future lookahead) on 75% tabletop workspace crops.
  2. End-to-end fine-tuning of the top N VideoMAE transformer blocks (`layers 8..11` + `fc_norm`
     + classification head) with spatial/color augmentation and label smoothing.
  3. Leak-free Tri-Modal Fusion:
     - Frozen `SigLIP 2 + DINOv2 + VideoMAE-SSv2` -> 5-fold OOF Probe -> Causal & Offline MS-TCN.
     - Validation-calibrated log-opinion-pool fusion combining End-to-End Fine-Tuned VideoMAE-SSv2
       probabilities with Tri-Modal Causal / Offline MS-TCN (zero in-sample train TCN leakage).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import load_config
from ikea_video_vlm.data.ikea_asm import VideoSample, load_action_vocab, load_splits, load_video_frames
from ikea_video_vlm.evaluation.temporal_metrics import evaluate_video_predictions
from ikea_video_vlm.models.hybrid_gating import HybridFusionCalibrator
from ikea_video_vlm.models.siglip_extractor import (
    HFSigLIPFrameExtractor,
    MockSigLIPFrameExtractor,
    extract_or_load_video_features,
)
from ikea_video_vlm.training.train_tcn import (
    apply_frame_probe_weights,
    compute_oof_probe_probabilities,
    predict_tcn_sequence,
    train_ms_tcn,
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _crop_and_resize_frame_u8(
    img: Image.Image,
    crop_frac: float = 0.75,
    size: int = 224,
) -> np.ndarray:
    """Apply tabletop workspace crop -> [3, H, W] uint8 (4x smaller RAM than float32)."""
    w, h = img.size
    cw, ch = int(round(w * crop_frac)), int(round(h * crop_frac))
    x0 = max(0, (w - cw) // 2)
    y0 = max(0, (h - ch) // 2)
    cropped = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((size, size), Image.BILINEAR)
    arr = np.asarray(cropped, dtype=np.uint8)  # [H, W, 3]
    return np.transpose(arr, (2, 0, 1))  # [3, H, W]


def load_video_tensor_frames(
    sample: VideoSample,
    crop_frac: float = 0.75,
    size: int = 224,
) -> np.ndarray:
    """Pre-decode a video into compact [T, 3, H, W] uint8 array (~3.5 GB total for 23.6k frames)."""
    pil_frames = load_video_frames(sample)
    return np.stack(
        [_crop_and_resize_frame_u8(im, crop_frac=crop_frac, size=size) for im in pil_frames],
        axis=0,
    )


def _normalize_clip_batch_u8(clips_u8: np.ndarray) -> np.ndarray:
    """Normalize [B, T, 3, H, W] uint8 -> ImageNet-normalized float32."""
    mean = IMAGENET_MEAN.reshape(1, 1, 3, 1, 1)
    std = IMAGENET_STD.reshape(1, 1, 3, 1, 1)
    return (clips_u8.astype(np.float32) / 255.0 - mean) / std


def build_causal_clip_indices(end_idx: int, num_frames: int = 16, temporal_step: int = 1) -> list[int]:
    """Strictly causal 16-frame clip ending at `end_idx` (ZERO future frames > end_idx)."""
    return [max(0, end_idx - (num_frames - 1 - k) * temporal_step) for k in range(num_frames)]


def _extract_videomae_embeddings_and_logits(
    model: nn.Module,
    video_frames_norm: np.ndarray,
    num_clip_frames: int = 16,
    stride: int = 2,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run strictly causal sliding-window VideoMAE over [T, 3, H, W] -> dense [T, D] embs & [T, C] logits."""
    T = video_frames_norm.shape[0]
    anchor_ts = list(range(0, T, max(1, stride)))
    if anchor_ts[-1] != T - 1:
        anchor_ts.append(T - 1)

    model.eval()
    emb_anchors: list[np.ndarray] = []
    logit_anchors: list[np.ndarray] = []

    t0 = time.perf_counter()
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    with torch.no_grad():
        for b0 in range(0, len(anchor_ts), batch_size):
            batch_ts = anchor_ts[b0 : b0 + batch_size]
            clips_u8 = np.stack(
                [video_frames_norm[build_causal_clip_indices(t, num_frames=num_clip_frames)] for t in batch_ts],
                axis=0,
            )  # [B, 16, 3, 224, 224] uint8
            clips = _normalize_clip_batch_u8(clips_u8)
            px = torch.from_numpy(clips).to(device=device, dtype=torch.float32)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 and device.type == "cuda")
            ):
                out = model(pixel_values=px, output_hidden_states=True)
                seq_feat = out.hidden_states[-1].mean(dim=1)  # [B, D]
                if hasattr(model, "fc_norm") and model.fc_norm is not None:
                    seq_feat = model.fc_norm(seq_feat)
                elif hasattr(model, "videomae") and hasattr(model.videomae, "layernorm"):
                    seq_feat = model.videomae.layernorm(seq_feat)
            seq_feat = F.normalize(seq_feat.float(), p=2, dim=-1)
            emb_anchors.append(seq_feat.cpu().numpy().astype(np.float32))
            logit_anchors.append(out.logits.float().cpu().numpy().astype(np.float32))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_frame = elapsed_ms / max(1, T)

    emb_a = np.concatenate(emb_anchors, axis=0)  # [M, D]
    log_a = np.concatenate(logit_anchors, axis=0)  # [M, C]

    # Strictly causal zero-order hold from most recent anchor <= t (NEVER interpolates from future anchor!)
    dense_emb = np.zeros((T, emb_a.shape[1]), dtype=np.float32)
    dense_log = np.zeros((T, log_a.shape[1]), dtype=np.float32)
    cur_k = 0
    for t in range(T):
        while cur_k + 1 < len(anchor_ts) and anchor_ts[cur_k + 1] <= t:
            cur_k += 1
        dense_emb[t] = emb_a[cur_k]
        dense_log[t] = log_a[cur_k]
    return dense_emb, dense_log, ms_per_frame


class _MockVideoMAE(nn.Module):
    """Lightweight deterministic mock matching VideoMAEForVideoClassification API for CPU tests."""

    def __init__(self, num_classes: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(3, hidden_dim)
        self.fc_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = False):
        # pixel_values: [B, T, C, H, W]
        pooled_rgb = pixel_values.mean(dim=(1, 3, 4))  # [B, 3]
        h = self.proj(pooled_rgb).unsqueeze(1)  # [B, 1, D]
        logits = self.classifier(self.fc_norm(h.mean(dim=1)))

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        o.hidden_states = (h,)
        return o


def _unfreeze_top_videomae_blocks(model: nn.Module, unfreeze_last_n: int = 4) -> tuple[int, int]:
    """Freeze all VideoMAE parameters except top N encoder layers, fc_norm, and classification head."""
    if not hasattr(model, "videomae"):
        for p in model.parameters():
            p.requires_grad = True
        tot = sum(p.numel() for p in model.parameters())
        return tot, tot

    for p in model.parameters():
        p.requires_grad = False

    layers = model.videomae.encoder.layer
    n_layers = len(layers)
    start_layer = max(0, n_layers - unfreeze_last_n)
    for idx in range(start_layer, n_layers):
        for p in layers[idx].parameters():
            p.requires_grad = True

    for attr in ("fc_norm", "classifier"):
        mod = getattr(model, attr, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = True
    if hasattr(model.videomae, "layernorm") and model.videomae.layernorm is not None:
        for p in model.videomae.layernorm.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def finetune_videomae_on_clips(
    model: nn.Module,
    train_samples: list[VideoSample],
    train_norm_frames: dict[str, np.ndarray],
    val_samples: list[VideoSample],
    val_norm_frames: dict[str, np.ndarray],
    id2name: dict[int, str],
    epochs: int = 6,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    unfreeze_last_n: int = 4,
    max_train_clips_per_epoch: int = 1600,
    num_clip_frames: int = 16,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    use_bf16: bool = True,
) -> dict[str, Any]:
    """End-to-end fine-tune top N VideoMAE-SSv2 blocks on strictly causal 16-frame clips."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    sorted_ids = sorted(id2name.keys())
    id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}

    trainable, total = _unfreeze_top_videomae_blocks(model, unfreeze_last_n=unfreeze_last_n)
    print(
        f"Fine-tuning VideoMAE-SSv2: trainable={trainable:,} / {total:,} "
        f"({100.0 * trainable / max(1, total):.2f}%), top {unfreeze_last_n} ViT blocks + head..."
    )

    # Build strided clip index pools (strictly causal: label at clip end frame t)
    train_by_class: dict[int, list[tuple[str, int, int]]] = {}
    for s in train_samples:
        for t in range(4, s.num_frames, 4):
            y_idx = id_to_idx[s.frame_labels[t]]
            train_by_class.setdefault(y_idx, []).append((s.video_id, t, y_idx))

    val_pool: list[tuple[str, int, int]] = []
    for s in val_samples:
        for t in range(4, s.num_frames, 6):
            val_pool.append((s.video_id, t, id_to_idx[s.frame_labels[t]]))

    # Differential LR: 3x higher LR for fresh classification head vs. pretrained ViT blocks
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "classifier" in n]
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "classifier" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr},
            {"params": head_params, "lr": lr * 3.0},
        ],
        weight_decay=weight_decay,
    )

    # Pre-sample per-epoch balanced + natural mixture (70% natural, 30% balanced) so rare classes learn without hurting MoF
    all_train_pool = [item for bucket in train_by_class.values() for item in bucket]
    steps_per_epoch = max(1, min(len(all_train_pool), max_train_clips_per_epoch) // batch_size)
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    best_val_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        # Mix 65% natural distribution + 35% class-balanced clips each epoch
        n_target = min(len(all_train_pool), max_train_clips_per_epoch)
        n_nat = int(round(n_target * 0.65))
        n_bal = n_target - n_nat
        epoch_items = rng.sample(all_train_pool, k=n_nat) if n_nat < len(all_train_pool) else list(all_train_pool)
        cls_keys = sorted(train_by_class.keys())
        for k_i in range(n_bal):
            c = cls_keys[k_i % len(cls_keys)]
            epoch_items.append(rng.choice(train_by_class[c]))
        rng.shuffle(epoch_items)

        ep_loss = 0.0
        n_batches = 0
        for b0 in range(0, len(epoch_items), batch_size):
            batch = epoch_items[b0 : b0 + batch_size]
            if not batch:
                continue
            clips_list = []
            y_list = []
            for vid_id, t_end, y_idx in batch:
                idxs = build_causal_clip_indices(t_end, num_frames=num_clip_frames)
                clip = (train_norm_frames[vid_id][idxs].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                # Fast vectorized photometric + horizontal-flip augmentation
                if rng.random() < 0.5:
                    clip = clip[:, :, :, ::-1].copy()
                if rng.random() < 0.6:
                    gain = rng.uniform(0.85, 1.15)
                    bias = rng.uniform(-0.10, 0.10)
                    clip = clip * gain + bias
                clips_list.append(clip)
                y_list.append(y_idx)

            px = torch.from_numpy(np.stack(clips_list, axis=0)).to(device=device, dtype=torch.float32)
            y = torch.tensor(y_list, dtype=torch.long, device=device)

            optimizer.zero_grad()
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 and device.type == "cuda")
            ):
                logits = model(pixel_values=px).logits
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            n_batches += 1

        # Validation pass
        model.eval()
        val_preds: list[int] = []
        val_gts: list[int] = []
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for b0 in range(0, len(val_pool), batch_size * 2):
                batch = val_pool[b0 : b0 + batch_size * 2]
                clips_u8 = np.stack(
                    [val_norm_frames[vid][build_causal_clip_indices(t, num_frames=num_clip_frames)] for vid, t, _ in batch],
                    axis=0,
                )
                clips = _normalize_clip_batch_u8(clips_u8)
                y = torch.tensor([y_idx for _, _, y_idx in batch], dtype=torch.long, device=device)
                px = torch.from_numpy(clips).to(device=device, dtype=torch.float32)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 and device.type == "cuda")
                ):
                    logits = model(pixel_values=px).logits.float()
                val_loss_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
                val_n += len(batch)
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                val_gts.extend(y.cpu().tolist())

        val_acc = 100.0 * sum(int(a == b) for a, b in zip(val_preds, val_gts)) / max(1, len(val_gts))
        val_loss = val_loss_sum / max(1, val_n)
        # Compute macro-F1 on val clips
        f1s = []
        for c in range(len(sorted_ids)):
            tp = sum(1 for a, b in zip(val_preds, val_gts) if a == c and b == c)
            fp = sum(1 for a, b in zip(val_preds, val_gts) if a == c and b != c)
            fn = sum(1 for a, b in zip(val_preds, val_gts) if a != c and b == c)
            if tp + fp + fn > 0:
                f1s.append(2.0 * tp / max(1, 2 * tp + fp + fn))
        val_mf1 = 100.0 * (sum(f1s) / max(1, len(f1s)))
        score = 0.55 * val_acc + 0.45 * val_mf1
        history.append(
            {
                "epoch": float(ep),
                "train_loss": round(ep_loss / max(1, n_batches), 4),
                "val_loss": round(val_loss, 4),
                "val_mof": round(val_acc, 2),
                "val_macro_f1": round(val_mf1, 2),
            }
        )
        print(
            f"  [Epoch {ep}/{epochs}] train_loss={ep_loss/max(1,n_batches):.4f} | "
            f"val_loss={val_loss:.4f} | val_MoF={val_acc:.2f}% | val_MacroF1={val_mf1:.2f}%"
        )
        if score >= best_val_score:
            best_val_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep

    model.load_state_dict(best_state)
    model.eval()
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / max(1, total), 2),
        "unfreeze_last_n": unfreeze_last_n,
        "best_epoch": best_epoch,
        "best_val_score": round(best_val_score, 2),
        "train_time_sec": round(time.perf_counter() - t_start, 1),
        "history": history,
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(s)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: VideoMAE-SSv2 Motion Backbone & End-to-End Fine-Tuning Ablation.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--backend", choices=["hf", "mock"], default="mock")
    parser.add_argument("--model-id", default="MCG-NJU/videomae-base-finetuned-ssv2")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--extract-stride", type=int, default=2, help="Anchor stride in frames @ 2Hz (2 = 1.0 Hz clips).")
    parser.add_argument("--tcn-epochs", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.tcn.epochs = int(args.tcn_epochs)
    id2name, na_id = load_action_vocab(cfg.data.processed_dir)
    splits = load_splits(cfg.data.processed_dir)
    sorted_ids = sorted(id2name.keys())
    id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}
    num_classes = len(sorted_ids)
    dev = torch.device("cuda" if (args.backend == "hf" and torch.cuda.is_available()) else "cpu")

    results_dir = Path(cfg.outputs.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing cached SigLIP 2 + DINOv2 dual-encoder embeddings
    dual_cache = str(Path(cfg.data.features_dir) / "dual_siglip_dinov2")
    siglip_ext = (
        HFSigLIPFrameExtractor(
            model_id=cfg.models.siglip_model_id,
            dinov2_model_id="facebook/dinov2-base",
            workspace_crop_frac=0.75,
        )
        if args.backend == "hf"
        else MockSigLIPFrameExtractor()
    )
    print("Loading cached SigLIP 2 + DINOv2 features...")
    dual_embs: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    for sp in ("train", "val", "test"):
        for s in splits[sp]:
            feat = extract_or_load_video_features(
                sample=s,
                extractor=siglip_ext,
                id2name=id2name,
                cache_dir=dual_cache,
                pert_name="clean",
                pert_type="clean",
                seed=cfg.seed,
            )
            dual_embs[sp][s.video_id] = feat.embeddings

    # 2. Pre-decode all videos once into normalized 224x224 tabletop crops (~500 MB RAM for 23.6k frames)
    img_size = 224 if args.backend == "hf" else 32
    print(f"Pre-decoding tabletop-cropped {img_size}x{img_size} frames for train/val/test...")
    norm_frames: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    for sp in ("train", "val", "test"):
        for s in splits[sp]:
            norm_frames[sp][s.video_id] = load_video_tensor_frames(s, crop_frac=0.75, size=img_size)

    # 3. Load VideoMAE-base-SSv2 (16-frame spatiotemporal motion backbone)
    if args.backend == "hf":
        from transformers import VideoMAEForVideoClassification

        print(f"Loading {args.model_id} on {dev}...")
        model = VideoMAEForVideoClassification.from_pretrained(
            args.model_id,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        ).to(dev)
    else:
        model = _MockVideoMAE(num_classes=num_classes, hidden_dim=32).to(dev)

    # --- Experiment A: FROZEN VideoMAE-SSv2 Motion Features + Tri-Modal Fusion (100% leak-free!) ---
    print("\n=== Experiment A: Frozen VideoMAE-SSv2 Motion Features (Causal 16-Frame Clips) ===")
    frozen_vmae: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}, "test": {}}
    vmae_ms_list: list[float] = []
    for sp in ("train", "val", "test"):
        for s in splits[sp]:
            emb, _, ms_f = _extract_videomae_embeddings_and_logits(
                model,
                norm_frames[sp][s.video_id],
                num_clip_frames=16,
                stride=args.extract_stride,
                batch_size=args.batch_size * 2,
                device=dev,
            )
            frozen_vmae[sp][s.video_id] = emb
            vmae_ms_list.append(ms_f)
    vmae_ms_per_frame = float(np.mean(vmae_ms_list))
    print(f"Frozen VideoMAE-SSv2 extracted ({vmae_ms_per_frame:.2f} ms/frame @ stride={args.extract_stride}).")

    def _eval_feature_stack(
        tag: str,
        trn_e: list[np.ndarray],
        val_e: list[np.ndarray],
        tst_e: list[np.ndarray],
        eff_fps: float,
    ) -> dict[str, Any]:
        trn_lbls = [s.frame_labels for s in splits["train"]]
        val_lbls = [s.frame_labels for s in splits["val"]]
        tst_lbls = [s.frame_labels for s in splits["test"]]
        trn_idx = [[id_to_idx[y] for y in seq] for seq in trn_lbls]

        oof_trn_p, full_probe_w = compute_oof_probe_probabilities(
            trn_e, trn_idx, num_classes=num_classes, n_folds=5, C=0.5
        )
        val_p = [apply_frame_probe_weights(full_probe_w, e) for e in val_e]
        tst_p = [apply_frame_probe_weights(full_probe_w, e) for e in tst_e]

        probe_preds = [[sorted_ids[int(i)] for i in np.argmax(p, axis=-1)] for p in tst_p]
        probe_rep = evaluate_video_predictions(
            f"{tag}_probe", tst_lbls, probe_preds, tst_p, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=eff_fps
        )

        c_res = train_ms_tcn(
            oof_trn_p, trn_lbls, val_p, val_lbls, id2name, cfg.tcn, causal=True, fps=cfg.data.sample_fps, na_id=na_id, seed=cfg.seed
        )
        o_res = train_ms_tcn(
            oof_trn_p, trn_lbls, val_p, val_lbls, id2name, cfg.tcn, causal=False, fps=cfg.data.sample_fps, na_id=na_id, seed=cfg.seed
        )

        c_val_logits, c_tst_logits, c_tst_probs, c_tst_preds = [], [], [], []
        o_val_logits, o_tst_logits, o_tst_probs, o_tst_preds = [], [], [], []
        for e in val_e:
            cl, _, _ = predict_tcn_sequence(c_res.model, c_res.scaler, e, probe_weights=full_probe_w)
            ol, _, _ = predict_tcn_sequence(o_res.model, o_res.scaler, e, probe_weights=full_probe_w)
            c_val_logits.append(cl)
            o_val_logits.append(ol)
        for e in tst_e:
            cl, cp, _ = predict_tcn_sequence(c_res.model, c_res.scaler, e, probe_weights=full_probe_w)
            ol, op, _ = predict_tcn_sequence(o_res.model, o_res.scaler, e, probe_weights=full_probe_w)
            c_tst_logits.append(cl)
            c_tst_probs.append(cp)
            c_tst_preds.append([sorted_ids[int(i)] for i in np.argmax(cp, axis=-1)])
            o_tst_logits.append(ol)
            o_tst_probs.append(op)
            o_tst_preds.append([sorted_ids[int(i)] for i in np.argmax(op, axis=-1)])

        c_rep = evaluate_video_predictions(
            f"{tag}_causal_tcn", tst_lbls, c_tst_preds, c_tst_probs, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=eff_fps
        )
        o_rep = evaluate_video_predictions(
            f"{tag}_offline_tcn", tst_lbls, o_tst_preds, o_tst_probs, id2name, fps=cfg.data.sample_fps, na_id=na_id, effective_fps=eff_fps
        )
        return {
            "probe": probe_rep.to_dict(),
            "causal_tcn": c_rep.to_dict(),
            "offline_tcn": o_rep.to_dict(),
            "c_val_logits": c_val_logits,
            "c_tst_logits": c_tst_logits,
            "o_val_logits": o_val_logits,
            "o_tst_logits": o_tst_logits,
        }

    # Evaluate (1) Frozen VideoMAE-SSv2 only, (2) Frozen Tri-Modal (SigLIP 2 + DINOv2 + VideoMAE-SSv2)
    vmae_only_res = _eval_feature_stack(
        "videomae_frozen",
        [frozen_vmae["train"][s.video_id] for s in splits["train"]],
        [frozen_vmae["val"][s.video_id] for s in splits["val"]],
        [frozen_vmae["test"][s.video_id] for s in splits["test"]],
        eff_fps=1000.0 / max(vmae_ms_per_frame, 1e-3),
    )
    tri_frozen_res = _eval_feature_stack(
        "trimodal_frozen",
        [np.concatenate([dual_embs["train"][s.video_id], frozen_vmae["train"][s.video_id]], axis=-1) for s in splits["train"]],
        [np.concatenate([dual_embs["val"][s.video_id], frozen_vmae["val"][s.video_id]], axis=-1) for s in splits["val"]],
        [np.concatenate([dual_embs["test"][s.video_id], frozen_vmae["test"][s.video_id]], axis=-1) for s in splits["test"]],
        eff_fps=1000.0 / max(vmae_ms_per_frame + 5.1, 1e-3),
    )

    # --- Experiment B: END-TO-END FINE-TUNED VideoMAE-SSv2 (Top N ViT Blocks + Head) ---
    print("\n=== Experiment B: End-to-End Fine-Tuning VideoMAE-SSv2 on Assembly101 Tabletop Crops ===")
    ft_summary = finetune_videomae_on_clips(
        model=model,
        train_samples=splits["train"],
        train_norm_frames=norm_frames["train"],
        val_samples=splits["val"],
        val_norm_frames=norm_frames["val"],
        id2name=id2name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        unfreeze_last_n=args.unfreeze_blocks,
        seed=cfg.seed,
        device=dev,
    )

    # Evaluate End-to-End Fine-Tuned VideoMAE-SSv2 directly on unseen val & test (100% leak-free!)
    ft_val_logits, ft_tst_logits, ft_tst_probs, ft_tst_preds = [], [], [], []
    for s in splits["val"]:
        _, lg, _ = _extract_videomae_embeddings_and_logits(
            model, norm_frames["val"][s.video_id], num_clip_frames=16, stride=args.extract_stride, batch_size=args.batch_size * 2, device=dev
        )
        ft_val_logits.append(lg)
    for s in splits["test"]:
        _, lg, _ = _extract_videomae_embeddings_and_logits(
            model, norm_frames["test"][s.video_id], num_clip_frames=16, stride=args.extract_stride, batch_size=args.batch_size * 2, device=dev
        )
        ft_tst_logits.append(lg)
        pr = _softmax_np(lg)
        ft_tst_probs.append(pr)
        ft_tst_preds.append([sorted_ids[int(i)] for i in np.argmax(pr, axis=-1)])

    tst_gt = [s.frame_labels for s in splits["test"]]
    ft_standalone_rep = evaluate_video_predictions(
        "videomae_ft_e2e",
        tst_gt,
        ft_tst_preds,
        ft_tst_probs,
        id2name,
        fps=cfg.data.sample_fps,
        na_id=na_id,
        effective_fps=1000.0 / max(vmae_ms_per_frame, 1e-3),
    )

    # --- Experiment C: Leak-Free Val-Calibrated Late Fusion (Fine-Tuned VideoMAE-SSv2 + Tri-Modal MS-TCN) ---
    val_y_flat = np.concatenate(
        [np.asarray([id_to_idx[y] for y in s.frame_labels], dtype=np.int64) for s in splits["val"]],
        axis=0,
    )
    ft_val_flat = np.concatenate(ft_val_logits, axis=0)

    def _fit_and_eval_fusion(name: str, base_val_logits: list[np.ndarray], base_tst_logits: list[np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
        cal = HybridFusionCalibrator()
        cal.fit(
            tcn_cal_logits=np.concatenate(base_val_logits, axis=0),
            vlm_raw_logits=ft_val_flat,
            y_true=val_y_flat,
        )
        f_preds, f_probs = [], []
        for bl, fl in zip(base_tst_logits, ft_tst_logits):
            fused_lg = cal.fuse_logits(bl, fl)
            pr = _softmax_np(fused_lg)
            f_probs.append(pr)
            f_preds.append([sorted_ids[int(i)] for i in np.argmax(pr, axis=-1)])
        rep = evaluate_video_predictions(
            name,
            tst_gt,
            f_preds,
            f_probs,
            id2name,
            fps=cfg.data.sample_fps,
            na_id=na_id,
            effective_fps=1000.0 / max(vmae_ms_per_frame + 5.1, 1e-3),
        )
        return rep.to_dict(), cal.to_dict()

    fused_causal_rep, fused_causal_cal = _fit_and_eval_fusion(
        "trimodal_ft_causal_fused", tri_frozen_res["c_val_logits"], tri_frozen_res["c_tst_logits"]
    )
    fused_offline_rep, fused_offline_cal = _fit_and_eval_fusion(
        "trimodal_ft_offline_fused", tri_frozen_res["o_val_logits"], tri_frozen_res["o_tst_logits"]
    )

    rows = [
        vmae_only_res["probe"],
        vmae_only_res["causal_tcn"],
        vmae_only_res["offline_tcn"],
        tri_frozen_res["probe"],
        tri_frozen_res["causal_tcn"],
        tri_frozen_res["offline_tcn"],
        ft_standalone_rep.to_dict(),
        fused_causal_rep,
        fused_offline_rep,
    ]

    print(f"\n=== Stage 4 VideoMAE-SSv2 Motion & End-to-End Fine-Tuning Results (Test = {len(splits['test'])} Videos) ===")
    print("Method                     | MoF Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 | B-MAE(s) |  ECE  | Eff FPS")
    print("-" * 108)
    for r in rows:
        print(
            f"{r['method']:26s} | {r['mof_acc']:6.2f}% |  {r['frame_macro_f1']:6.2f}% | "
            f"{r['edit_score']:4.1f} | {r['f1_10']:5.1f} | {r['f1_25']:5.1f} | {r['f1_50']:5.1f} | "
            f"{r['boundary_mae_sec']:8.2f} | {r['ece']:5.3f} | {r['effective_fps']:7.1f}"
        )
    print(f"\nCausal Fusion Calibrator : {fused_causal_cal}")
    print(f"Offline Fusion Calibrator: {fused_offline_cal}")

    out_payload = {
        "backend": args.backend,
        "model_id": args.model_id,
        "vmae_ms_per_frame": round(vmae_ms_per_frame, 3),
        "finetune_summary": ft_summary,
        "fused_causal_calibrator": fused_causal_cal,
        "fused_offline_calibrator": fused_offline_cal,
        "results": rows,
    }
    out_path = results_dir / "stage4_videomae_report.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved Stage 4 VideoMAE report -> {out_path}")


if __name__ == "__main__":
    main()
