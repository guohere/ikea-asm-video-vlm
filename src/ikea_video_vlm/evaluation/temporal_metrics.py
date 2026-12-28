"""Standard temporal action segmentation metrics (Lea et al. / MS-TCN / IKEA ASM protocol).

Implements:
  - Frame Accuracy (MoF, %)
  - Frame Macro-F1 (%) & Frame Micro-F1 (%)
  - Edit Score (normalized Levenshtein similarity on collapsed segment sequences, %)
  - Segmental F1@{10, 25, 50} (greedy class-matched temporal IoU matching, %)
  - Boundary MAE (seconds) on IoU >= 0.10 matched segments
  - Top-1 Multiclass Expected Calibration Error (ECE)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score

from ikea_video_vlm.schemas import ActionSegment, collapse_frame_labels_to_segments


@dataclass
class TemporalEvalReport:
    method: str
    num_videos: int
    num_frames: int
    mof_acc: float
    frame_macro_f1: float
    edit_score: float
    f1_10: float
    f1_25: float
    f1_50: float
    boundary_mae_sec: float
    ece: float
    effective_fps: float
    vlm_call_rate: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _levenshtein_distance(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[n]


def compute_edit_score(
    gt_segments: Sequence[ActionSegment],
    pred_segments: Sequence[ActionSegment],
) -> float:
    """Normalized Levenshtein similarity in [0, 100] over collapsed action sequences."""
    gt_seq = [s.action_id for s in gt_segments]
    pred_seq = [s.action_id for s in pred_segments]
    if not gt_seq and not pred_seq:
        return 100.0
    denom = max(len(gt_seq), len(pred_seq))
    dist = _levenshtein_distance(gt_seq, pred_seq)
    return float((1.0 - dist / denom) * 100.0)


def segment_temporal_iou(a: ActionSegment, b: ActionSegment) -> float:
    inter = max(0, min(a.end_frame, b.end_frame) - max(a.start_frame, b.start_frame))
    union = max(a.end_frame, b.end_frame) - min(a.start_frame, b.start_frame)
    if union <= 0:
        return 0.0
    return float(inter / union)


def match_segments_at_iou(
    gt_segments: Sequence[ActionSegment],
    pred_segments: Sequence[ActionSegment],
    iou_threshold: float,
) -> tuple[int, int, int, list[float]]:
    """Standard greedy class-matched segmental TP/FP/FN + matched boundary errors (sec)."""
    matched_gt = [False] * len(gt_segments)
    tp = 0
    fp = 0
    boundary_errors: list[float] = []

    for p in pred_segments:
        best_iou = -1.0
        best_idx = -1
        for g_idx, g in enumerate(gt_segments):
            if matched_gt[g_idx] or g.action_id != p.action_id:
                continue
            iou = segment_temporal_iou(g, p)
            if iou > best_iou:
                best_iou = iou
                best_idx = g_idx
        if best_idx >= 0 and best_iou >= iou_threshold:
            matched_gt[best_idx] = True
            tp += 1
            g = gt_segments[best_idx]
            err_sec = 0.5 * (abs(g.start_sec - p.start_sec) + abs(g.end_sec - p.end_sec))
            boundary_errors.append(err_sec)
        else:
            fp += 1

    fn = sum(1 for m in matched_gt if not m)
    return tp, fp, fn, boundary_errors


def compute_multiclass_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Top-1 confidence Expected Calibration Error (lower is better)."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(probs, axis=-1)
    predictions = np.argmax(probs, axis=-1)
    correct = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_bin = float(np.mean(correct[mask]))
            conf_bin = float(np.mean(confidences[mask]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_video_predictions(
    method: str,
    gt_labels_per_video: Sequence[Sequence[int]],
    pred_labels_per_video: Sequence[Sequence[int]],
    pred_probs_per_video: Sequence[np.ndarray] | None,
    id2name: dict[int, str],
    fps: float = 2.0,
    ignore_na_in_segments: bool = True,
    na_id: int = 0,
    effective_fps: float = 0.0,
    vlm_call_rate: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> TemporalEvalReport:
    """Compute full temporal action segmentation suite across a video split."""
    if len(gt_labels_per_video) != len(pred_labels_per_video):
        raise ValueError("Mismatch in number of GT vs predicted videos.")

    all_gt: list[int] = []
    all_pred: list[int] = []
    all_probs: list[np.ndarray] = []

    edit_scores: list[float] = []
    thresholds = (0.10, 0.25, 0.50)
    totals = {thr: [0, 0, 0] for thr in thresholds}  # [tp, fp, fn]
    boundary_errs_10: list[float] = []

    ignore_ids = {na_id} if ignore_na_in_segments else set()

    for idx, (gt_v, pred_v) in enumerate(zip(gt_labels_per_video, pred_labels_per_video)):
        if len(gt_v) != len(pred_v):
            raise ValueError(
                f"Video {idx} length mismatch: gt={len(gt_v)} vs pred={len(pred_v)}"
            )
        all_gt.extend(int(x) for x in gt_v)
        all_pred.extend(int(x) for x in pred_v)
        if pred_probs_per_video is not None:
            all_probs.append(np.asarray(pred_probs_per_video[idx], dtype=np.float64))

        gt_segs = collapse_frame_labels_to_segments(
            list(gt_v), id2name=id2name, fps=fps, ignore_class_ids=ignore_ids
        )
        pred_segs = collapse_frame_labels_to_segments(
            list(pred_v), id2name=id2name, fps=fps, ignore_class_ids=ignore_ids
        )
        edit_scores.append(compute_edit_score(gt_segs, pred_segs))

        for thr in thresholds:
            tp, fp, fn, b_errs = match_segments_at_iou(gt_segs, pred_segs, iou_threshold=thr)
            totals[thr][0] += tp
            totals[thr][1] += fp
            totals[thr][2] += fn
            if thr == 0.10:
                boundary_errs_10.extend(b_errs)

    y_true = np.asarray(all_gt, dtype=np.int64)
    y_pred = np.asarray(all_pred, dtype=np.int64)

    mof_acc = float(np.mean(y_true == y_pred) * 100.0) if len(y_true) > 0 else 0.0
    present_classes = sorted(set(all_gt))
    frame_macro_f1 = (
        float(f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0) * 100.0)
        if len(y_true) > 0
        else 0.0
    )

    def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
        denom = 2 * tp + fp + fn
        return float((2 * tp / denom) * 100.0) if denom > 0 else 0.0

    f1_10 = _f1_from_counts(*totals[0.10])
    f1_25 = _f1_from_counts(*totals[0.25])
    f1_50 = _f1_from_counts(*totals[0.50])
    mean_edit = float(np.mean(edit_scores)) if edit_scores else 0.0
    b_mae = float(np.mean(boundary_errs_10)) if boundary_errs_10 else float("nan")

    if all_probs:
        probs_cat = np.concatenate(all_probs, axis=0)
        ece = compute_multiclass_ece(y_true, probs_cat)
    else:
        ece = 0.0

    return TemporalEvalReport(
        method=method,
        num_videos=len(gt_labels_per_video),
        num_frames=len(y_true),
        mof_acc=round(mof_acc, 2),
        frame_macro_f1=round(frame_macro_f1, 2),
        edit_score=round(mean_edit, 2),
        f1_10=round(f1_10, 2),
        f1_25=round(f1_25, 2),
        f1_50=round(f1_50, 2),
        boundary_mae_sec=round(b_mae, 3) if np.isfinite(b_mae) else -1.0,
        ece=round(ece, 4),
        effective_fps=round(float(effective_fps), 2),
        vlm_call_rate=round(float(vlm_call_rate), 4),
        extra=dict(extra or {}),
    )
