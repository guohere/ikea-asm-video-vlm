"""Training, checkpointing, calibration, and few-shot adaptation for MS-TCN-lite."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F

from ikea_video_vlm.config import TCNConfig
from ikea_video_vlm.evaluation.temporal_metrics import evaluate_video_predictions
from ikea_video_vlm.models.temporal_tcn import (
    MultiStageTCN,
    TemperatureScaler,
    tmse_smoothing_loss,
)


@dataclass
class TCNTrainResult:
    model: MultiStageTCN
    scaler: TemperatureScaler
    best_epoch: int
    best_val_f1_25: float
    best_val_mof: float
    temperature: float
    num_params: int
    train_time_sec: float
    history: list[dict[str, float]] = field(default_factory=list)


def _compute_class_weights(
    label_seqs: Sequence[Sequence[int]],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for seq in label_seqs:
        for lbl in seq:
            if 0 <= lbl < num_classes:
                counts[lbl] += 1.0
    # Smooth inverse-sqrt weighting prevents exploding weights on rare actions
    total = max(1.0, float(np.sum(counts)))
    weights = np.ones(num_classes, dtype=np.float32)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = float(np.sqrt(total / (num_classes * counts[c])))
        else:
            weights[c] = 1.0
    weights = np.clip(weights, 0.25, 4.0)
    weights = weights / float(np.mean(weights))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def fit_frame_probe_weights(
    embeddings_list: Sequence[np.ndarray],
    labels_list: Sequence[Sequence[int]],
    num_classes: int,
    C: float = 0.5,
    sample_weights_list: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit L2-regularized multinomial frame probe and return pure-numpy weights."""
    X = np.concatenate(embeddings_list, axis=0)
    y = np.concatenate([np.asarray(seq, dtype=np.int64) for seq in labels_list], axis=0)
    sw = (
        np.concatenate(sample_weights_list, axis=0)
        if sample_weights_list is not None
        else None
    )
    clf = LogisticRegression(C=C, max_iter=300)
    clf.fit(X, y, sample_weight=sw)
    return {
        "coef": clf.coef_.astype(np.float32),
        "intercept": clf.intercept_.astype(np.float32),
        "classes": clf.classes_.astype(np.int64),
        "num_classes": int(num_classes),
    }


def apply_frame_probe_weights(
    probe_weights: dict[str, Any],
    embeddings: np.ndarray,
) -> np.ndarray:
    """Compute calibrated frame-wise class probabilities [T, C] strictly per frame (0 lookahead)."""
    coef = np.asarray(probe_weights["coef"], dtype=np.float32)
    intercept = np.asarray(probe_weights["intercept"], dtype=np.float32)
    classes = np.asarray(probe_weights["classes"], dtype=np.int64)
    num_classes = int(probe_weights["num_classes"])

    logits = embeddings.astype(np.float32) @ coef.T + intercept[None, :]
    if logits.shape[1] == 1 and len(classes) == 2:
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -30.0, 30.0)))
        raw_probs = np.stack([1.0 - p1, p1], axis=-1)
    else:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        raw_probs = exps / np.sum(exps, axis=-1, keepdims=True)

    out = np.zeros((embeddings.shape[0], num_classes), dtype=np.float32)
    for col, cls_idx in enumerate(classes):
        if 0 <= int(cls_idx) < num_classes:
            out[:, int(cls_idx)] = raw_probs[:, col]
    return out


def compute_oof_probe_probabilities(
    train_embeddings: Sequence[np.ndarray],
    train_idx_labels: Sequence[Sequence[int]],
    num_classes: int,
    n_folds: int = 5,
    C: float = 0.5,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Compute leak-free video-grouped out-of-fold frame probabilities + full-train probe weights."""
    n_vids = len(train_embeddings)
    k = min(n_folds, n_vids)
    oof_probs: list[np.ndarray | None] = [None] * n_vids
    if k >= 2:
        for fold in range(k):
            val_idx = [i for i in range(n_vids) if i % k == fold]
            trn_idx = [i for i in range(n_vids) if i % k != fold]
            w_f = fit_frame_probe_weights(
                [train_embeddings[i] for i in trn_idx],
                [train_idx_labels[i] for i in trn_idx],
                num_classes=num_classes,
                C=C,
            )
            for i in val_idx:
                oof_probs[i] = apply_frame_probe_weights(w_f, train_embeddings[i])

    full_weights = fit_frame_probe_weights(
        train_embeddings, train_idx_labels, num_classes=num_classes, C=C
    )
    final_oof = [
        p if p is not None else apply_frame_probe_weights(full_weights, train_embeddings[i])
        for i, p in enumerate(oof_probs)
    ]
    return final_oof, full_weights


def compute_oof_causal_tcn_predictions(
    train_embeddings: Sequence[np.ndarray],
    train_labels: Sequence[Sequence[int]],
    id2name: dict[int, str],
    cfg: TCNConfig,
    n_folds: int = 5,
    fps: float = 2.0,
    na_id: int = 0,
    seed: int = 42,
    device: str | None = None,
) -> tuple[list[list[int]], float]:
    """Compute leak-free 5-fold video-grouped OOF Causal MS-TCN predictions for training videos.

    Each held-out fold video is predicted using a Probe + Causal MS-TCN trained strictly on the
    remaining folds (zero exposure of held-out videos to either the frame probe or the TCN),
    eliminating in-sample System-1 exposure bias when building history-conditioned VLM SFT prompts.
    """
    sorted_ids = sorted(id2name.keys())
    id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}
    num_classes = len(sorted_ids)
    n_vids = len(train_embeddings)
    k = min(n_folds, n_vids)
    oof_preds: list[list[int] | None] = [None] * n_vids

    if k < 2:
        idx_lbls = [[id_to_idx[int(y)] for y in seq] for seq in train_labels]
        oof_p, full_w = compute_oof_probe_probabilities(
            train_embeddings, idx_lbls, num_classes=num_classes, n_folds=2, C=0.5
        )
        res = train_ms_tcn(
            oof_p, train_labels, [], [], id2name, cfg, causal=True, fps=fps, na_id=na_id, seed=seed, device=device
        )
        for i, emb in enumerate(train_embeddings):
            _, pr, _ = predict_tcn_sequence(res.model, None, emb, device=device, probe_weights=full_w)
            oof_preds[i] = [sorted_ids[int(c)] for c in np.argmax(pr, axis=-1)]
    else:
        for fold in range(k):
            val_idx = [i for i in range(n_vids) if i % k == fold]
            trn_idx = [i for i in range(n_vids) if i % k != fold]
            if not trn_idx:
                continue

            # Hold out 1 training-fold video for internal early stopping so val_idx stays 100% unseen.
            if len(trn_idx) >= 4:
                inner_val_idx = [trn_idx[-1]]
                inner_trn_idx = trn_idx[:-1]
            else:
                inner_val_idx = []
                inner_trn_idx = trn_idx

            inner_embs = [train_embeddings[i] for i in inner_trn_idx]
            inner_lbls = [train_labels[i] for i in inner_trn_idx]
            inner_idx_lbls = [[id_to_idx[int(y)] for y in seq] for seq in inner_lbls]

            inner_oof_probs, fold_probe_w = compute_oof_probe_probabilities(
                inner_embs,
                inner_idx_lbls,
                num_classes=num_classes,
                n_folds=min(4, len(inner_trn_idx)),
                C=0.5,
            )
            inner_val_probs = [
                apply_frame_probe_weights(fold_probe_w, train_embeddings[i]) for i in inner_val_idx
            ]
            inner_val_lbls = [train_labels[i] for i in inner_val_idx]

            fold_res = train_ms_tcn(
                train_embeddings=inner_oof_probs,
                train_labels=inner_lbls,
                val_embeddings=inner_val_probs,
                val_labels=inner_val_lbls,
                id2name=id2name,
                cfg=cfg,
                causal=True,
                fps=fps,
                na_id=na_id,
                seed=seed + fold,
                device=device,
            )
            for i in val_idx:
                _, pr, _ = predict_tcn_sequence(
                    fold_res.model, None, train_embeddings[i], device=device, probe_weights=fold_probe_w
                )
                oof_preds[i] = [sorted_ids[int(c)] for c in np.argmax(pr, axis=-1)]

    final_preds = [
        p if p is not None else [sorted_ids[0]] * len(train_labels[i])
        for i, p in enumerate(oof_preds)
    ]
    correct = sum(
        sum(int(a == b) for a, b in zip(gt, pr))
        for gt, pr in zip(train_labels, final_preds)
    )
    total = max(1, sum(len(gt) for gt in train_labels))
    oof_mof = round(100.0 * correct / total, 2)
    return final_preds, oof_mof


def predict_tcn_sequence(
    model: MultiStageTCN,
    scaler: TemperatureScaler | None,
    embeddings: np.ndarray,
    device: str | torch.device | None = None,
    probe_weights: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference on a single video embedding matrix [T, D] -> (cal_logits, probs, ms/frame)."""
    dev = torch.device(device or next(model.parameters()).device)
    model.eval()
    t0 = time.perf_counter()
    inp = apply_frame_probe_weights(probe_weights, embeddings) if probe_weights is not None else embeddings
    x = torch.tensor(inp.T[None, :, :], dtype=torch.float32, device=dev)  # [1, D_in, T]
    with torch.no_grad():
        stage_outs = model(x)
        raw_logits = stage_outs[-1][0].T.cpu().numpy().astype(np.float32)  # [T, C]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_frame = elapsed_ms / max(1, embeddings.shape[0])

    if scaler is not None:
        cal_logits = scaler.scale_logits(raw_logits)
        probs = scaler.predict_probs(raw_logits)
    else:
        cal_logits = raw_logits
        shifted = cal_logits - np.max(cal_logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)
    return cal_logits, probs, ms_per_frame


def train_ms_tcn(
    train_embeddings: Sequence[np.ndarray],
    train_labels: Sequence[Sequence[int]],
    val_embeddings: Sequence[np.ndarray],
    val_labels: Sequence[Sequence[int]],
    id2name: dict[int, str],
    cfg: TCNConfig,
    causal: bool = True,
    fps: float = 2.0,
    na_id: int = 0,
    seed: int = 42,
    device: str | None = None,
) -> TCNTrainResult:
    """Train Causal or Bidirectional MS-TCN-lite + post-hoc Temperature Scaling on val."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sorted_ids = sorted(id2name.keys())
    id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}
    num_classes = len(sorted_ids)
    in_dim = int(train_embeddings[0].shape[1])

    model = MultiStageTCN(
        in_dim=in_dim,
        num_classes=num_classes,
        num_stages=cfg.num_stages,
        num_layers=cfg.num_layers,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        causal=causal,
    ).to(dev)

    train_idx_labels = [[id_to_idx[int(y)] for y in seq] for seq in train_labels]
    val_idx_labels = [[id_to_idx[int(y)] for y in seq] for seq in val_labels]

    class_weights = (
        _compute_class_weights(train_idx_labels, num_classes=num_classes, device=dev)
        if cfg.class_weighted_ce
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.learning_rate * 0.05
    )

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_f1_25 = 0.0
    best_val_mof = 0.0
    history: list[dict[str, float]] = []

    indices = list(range(len(train_embeddings)))
    t_start = time.perf_counter()

    grad_accum = min(2, max(1, len(indices)))
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        random.shuffle(indices)
        epoch_loss = 0.0
        optimizer.zero_grad()
        for step_i, idx in enumerate(indices, start=1):
            emb = train_embeddings[idx]
            lbl = train_idx_labels[idx]
            x = torch.tensor(emb.T[None, :, :], dtype=torch.float32, device=dev)
            # Only apply input channel dropout on high-dim embeddings; NEVER erase low-dim class probability channels!
            if in_dim > 32:
                x = F.dropout(x, p=0.20, training=True)
            y = torch.tensor(lbl, dtype=torch.long, device=dev).unsqueeze(0)  # [1, T]

            stage_outs = model(x)
            loss = x.new_tensor(0.0)
            for out in stage_outs:
                ce = F.cross_entropy(out, y, weight=class_weights)
                smooth = tmse_smoothing_loss(out)
                loss = loss + ce + cfg.tmse_weight * smooth
            (loss / grad_accum).backward()
            epoch_loss += float(loss.item())

            if step_i % grad_accum == 0 or step_i == len(indices):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        avg_loss = epoch_loss / max(1, len(indices))

        # Evaluate on val split every epoch (fast: <50ms)
        if val_embeddings:
            pred_seqs: list[list[int]] = []
            for v_emb in val_embeddings:
                _, probs, _ = predict_tcn_sequence(model, None, v_emb, device=dev)
                pred_seqs.append([sorted_ids[int(i)] for i in np.argmax(probs, axis=-1)])
            rep = evaluate_video_predictions(
                method="val_check",
                gt_labels_per_video=val_labels,
                pred_labels_per_video=pred_seqs,
                pred_probs_per_video=None,
                id2name=id2name,
                fps=fps,
                na_id=na_id,
            )
            score = 0.40 * rep.f1_25 + 0.30 * rep.frame_macro_f1 + 0.30 * rep.mof_acc
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": round(avg_loss, 4),
                    "val_mof": rep.mof_acc,
                    "val_f1_25": rep.f1_25,
                    "val_edit": rep.edit_score,
                }
            )
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                best_val_f1_25 = rep.f1_25
                best_val_mof = rep.mof_acc
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    train_time_sec = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    model.eval()

    # Fit post-hoc TemperatureScaler on val split
    scaler = TemperatureScaler(temperature=1.0)
    if val_embeddings:
        val_raw_logits_list: list[np.ndarray] = []
        val_y_list: list[np.ndarray] = []
        for v_emb, v_lbl in zip(val_embeddings, val_idx_labels):
            logits, _, _ = predict_tcn_sequence(model, None, v_emb, device=dev)
            val_raw_logits_list.append(logits)
            val_y_list.append(np.asarray(v_lbl, dtype=np.int64))
        scaler.fit(
            np.concatenate(val_raw_logits_list, axis=0),
            np.concatenate(val_y_list, axis=0),
        )

    return TCNTrainResult(
        model=model,
        scaler=scaler,
        best_epoch=best_epoch,
        best_val_f1_25=best_val_f1_25,
        best_val_mof=best_val_mof,
        temperature=scaler.temperature,
        num_params=model.count_parameters(),
        train_time_sec=round(train_time_sec, 2),
        history=history,
    )


def finetune_tcn_few_shot(
    base_model: MultiStageTCN,
    support_embeddings: Sequence[np.ndarray],
    support_masked_labels: Sequence[Sequence[int]],
    epochs: int = 8,
    lr: float = 1e-4,
    tmse_weight: float = 0.35,
    l2_anchor_weight: float = 0.05,
    seed: int = 42,
) -> MultiStageTCN:
    """Gently adapt a pretrained Causal MS-TCN-lite on K clips with L2-SP anchor regularization
    to prevent catastrophic forgetting on tiny K-shot support sets."""
    torch.manual_seed(seed)
    adapted = copy.deepcopy(base_model)
    dev = next(adapted.parameters()).device
    base_params = [p.detach().clone() for p in base_model.parameters()]
    adapted.train()
    opt = torch.optim.AdamW(adapted.parameters(), lr=lr, weight_decay=1e-3)

    has_supervision = any(any(y >= 0 for y in seq) for seq in support_masked_labels)
    if not has_supervision:
        adapted.eval()
        return adapted

    for _ in range(epochs):
        for emb, masked_lbl in zip(support_embeddings, support_masked_labels):
            if not any(y >= 0 for y in masked_lbl):
                continue
            x = torch.tensor(emb.T[None, :, :], dtype=torch.float32, device=dev)
            y = torch.tensor(masked_lbl, dtype=torch.long, device=dev).unsqueeze(0)
            opt.zero_grad()
            stage_outs = adapted(x)
            loss = x.new_tensor(0.0)
            for out in stage_outs:
                ce = F.cross_entropy(out, y, ignore_index=-100)
                smooth = tmse_smoothing_loss(out)
                loss = loss + ce + tmse_weight * smooth
            # L2-SP anchor penalty keeps adapted weights close to pretrained base TCN
            if l2_anchor_weight > 0.0:
                anchor = sum((p - bp).pow(2).sum() for p, bp in zip(adapted.parameters(), base_params))
                loss = loss + l2_anchor_weight * anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted.parameters(), max_norm=1.0)
            opt.step()

    adapted.eval()
    return adapted


def save_tcn_checkpoint(
    path: str | Path,
    model: MultiStageTCN,
    scaler: TemperatureScaler,
    id2name: dict[int, str],
    extra: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "arch": {
            "in_dim": model.in_dim,
            "num_classes": model.num_classes,
            "num_stages": model.num_stages,
            "num_layers": model.num_layers,
            "hidden_dim": model.hidden_dim,
            "causal": model.causal,
        },
        "temperature": scaler.temperature,
        "id2name": {str(k): v for k, v in id2name.items()},
        "extra": extra or {},
    }
    torch.save(payload, out)
    return out


def load_tcn_checkpoint(
    path: str | Path, device: str | None = None
) -> tuple[MultiStageTCN, TemperatureScaler, dict[str, Any]]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    arch = ckpt["arch"]
    model = MultiStageTCN(
        in_dim=int(arch["in_dim"]),
        num_classes=int(arch["num_classes"]),
        num_stages=int(arch["num_stages"]),
        num_layers=int(arch["num_layers"]),
        hidden_dim=int(arch["hidden_dim"]),
        causal=bool(arch["causal"]),
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = TemperatureScaler(temperature=float(ckpt.get("temperature", 1.0)))
    return model, scaler, dict(ckpt.get("extra", {}))
