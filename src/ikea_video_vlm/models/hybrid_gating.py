"""System-1 (Causal TCN) -> System-2 (Qwen3-VL-4B) Calibrated Entropy-Gated Hybrid Router.

Core idea:
  - Run lightweight SigLIP 2 + Causal MS-TCN-lite at full stream rate (~30-100+ FPS).
  - Fit `HybridFusionCalibrator` on the validation split to learn:
      1) `vlm_temperature` (T_vlm > 0): post-hoc temperature scaling for System-2 VLM logits.
      2) `alpha_vlm` in [0, 1]: optimal logarithmic opinion pool weight minimizing val NLL:
            fused_logp = (1 - alpha_vlm) * log_softmax(z_tcn) + alpha_vlm * log_softmax(z_vlm / T_vlm)
    This guarantees calibrated probabilities (low ECE) and prevents a weaker zero-shot VLM
    from degrading an in-domain Causal TCN, while letting a stronger/LoRA VLM boost uncertain
    transition and occlusion windows!
  - Escalate ONLY the top-`vlm_budget` (0%, 10%, 25%, 50%, 100%) highest-uncertainty windows
    to System-2 and measure exact Effective Stream FPS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from ikea_video_vlm.data.ikea_asm import ClipWindow, VideoSample, extract_clip_windows
from ikea_video_vlm.models.video_vlm import (
    BaseVideoVLMEngine,
    ClipPrediction,
    format_causal_history_summary,
)


@dataclass
class HybridVideoOutput:
    video_id: str
    pred_labels: list[int]
    pred_probs: np.ndarray        # [T, C]
    pred_logits: np.ndarray       # [T, C]
    escalated_window_indices: list[int]
    escalated_frames: list[int]
    vlm_calls: int
    total_windows: int
    effective_fps: float
    total_wall_ms: float


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def _log_softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return (shifted - lse).astype(np.float32)


def compute_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Per-frame normalized Shannon entropy in [0, 1]."""
    p = np.clip(probs, 1e-8, 1.0)
    num_classes = p.shape[-1]
    ent = -np.sum(p * np.log(p), axis=-1)
    max_ent = np.log(max(2, num_classes))
    return (ent / max_ent).astype(np.float32)


def score_window_uncertainty(
    tcn_probs: np.ndarray,
    windows: list[ClipWindow],
) -> np.ndarray:
    """Rank sliding windows by calibrated predictive entropy + boundary-transition bonus."""
    frame_ent = compute_normalized_entropy(tcn_probs)
    frame_preds = np.argmax(tcn_probs, axis=-1)
    scores = np.zeros(len(windows), dtype=np.float32)
    for i, w in enumerate(windows):
        sub_ent = frame_ent[w.start_frame : w.end_frame]
        sub_preds = frame_preds[w.start_frame : w.end_frame]
        mean_ent = float(np.mean(sub_ent)) if len(sub_ent) else 0.0
        boundary_bonus = 0.15 if len(set(sub_preds.tolist())) > 1 else 0.0
        scores[i] = mean_ent + boundary_bonus
    return scores


class HybridFusionCalibrator:
    """Validation-fitted VLM Temperature Scaling + Logarithmic Opinion Pool late-fusion calibrator."""

    def __init__(
        self,
        vlm_temperature: float = 1.0,
        alpha_vlm: float = 0.35,
    ) -> None:
        self.vlm_temperature = float(max(0.05, vlm_temperature))
        self.alpha_vlm = float(np.clip(alpha_vlm, 0.0, 1.0))
        self.val_nll_tcn: float | None = None
        self.val_nll_vlm_raw: float | None = None
        self.val_nll_vlm_cal: float | None = None
        self.val_nll_fused: float | None = None

    def fit(
        self,
        tcn_cal_logits: np.ndarray,
        vlm_raw_logits: np.ndarray,
        y_true: np.ndarray,
    ) -> dict[str, float]:
        """Fit T_vlm and alpha_vlm on validation frames/clips minimizing multiclass NLL."""
        if len(y_true) == 0:
            return self.to_dict()

        tcn_t = torch.tensor(tcn_cal_logits, dtype=torch.float32)
        vlm_t = torch.tensor(vlm_raw_logits, dtype=torch.float32)
        y_t = torch.tensor(y_true, dtype=torch.long)

        with torch.no_grad():
            logp_tcn = F.log_softmax(tcn_t, dim=-1)
            self.val_nll_tcn = float(F.nll_loss(logp_tcn, y_t).item())
            self.val_nll_vlm_raw = float(F.cross_entropy(vlm_t, y_t).item())

        # Step 1: Post-hoc Temperature Scaling for System-2 VLM logits
        log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)

        def _temp_closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_temp).clamp(min=0.1, max=15.0)
            loss = F.cross_entropy(vlm_t / temp, y_t)
            loss.backward()
            return loss

        opt.step(_temp_closure)
        self.vlm_temperature = float(torch.exp(log_temp).clamp(min=0.1, max=15.0).item())

        with torch.no_grad():
            logp_vlm = F.log_softmax(vlm_t / self.vlm_temperature, dim=-1)
            self.val_nll_vlm_cal = float(F.nll_loss(logp_vlm, y_t).item())

            # Step 2: Exact 1D grid search over alpha_vlm in [0.0, 1.0] (101 points -> global optimum!)
            best_alpha = 0.0
            best_nll = float("inf")
            for a in np.linspace(0.0, 1.0, 101):
                fused = (1.0 - float(a)) * logp_tcn + float(a) * logp_vlm
                nll = float(F.cross_entropy(fused, y_t).item())
                if nll < best_nll:
                    best_nll = nll
                    best_alpha = float(a)

            self.alpha_vlm = round(best_alpha, 4)
            self.val_nll_fused = round(best_nll, 5)

        return self.to_dict()

    def calibrate_vlm_log_probs(self, vlm_raw_logits: np.ndarray) -> np.ndarray:
        scaled = np.asarray(vlm_raw_logits, dtype=np.float32) / self.vlm_temperature
        return _log_softmax_2d(scaled)

    def fuse_logits(
        self,
        tcn_cal_logits: np.ndarray,
        vlm_raw_logits: np.ndarray,
        alpha_override: float | None = None,
    ) -> np.ndarray:
        """Combine calibrated log-probabilities via a logarithmic opinion pool."""
        alpha = self.alpha_vlm if alpha_override is None else float(np.clip(alpha_override, 0.0, 1.0))
        logp_tcn = _log_softmax_2d(np.asarray(tcn_cal_logits, dtype=np.float32))
        logp_vlm = self.calibrate_vlm_log_probs(vlm_raw_logits)
        return ((1.0 - alpha) * logp_tcn + alpha * logp_vlm).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vlm_temperature": round(self.vlm_temperature, 4),
            "alpha_vlm": round(self.alpha_vlm, 4),
            "val_nll_tcn": round(self.val_nll_tcn, 5) if self.val_nll_tcn is not None else None,
            "val_nll_vlm_raw": round(self.val_nll_vlm_raw, 5) if self.val_nll_vlm_raw is not None else None,
            "val_nll_vlm_cal": round(self.val_nll_vlm_cal, 5) if self.val_nll_vlm_cal is not None else None,
            "val_nll_fused": round(self.val_nll_fused, 5) if self.val_nll_fused is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HybridFusionCalibrator":
        cal = cls(
            vlm_temperature=float(data.get("vlm_temperature", 1.0)),
            alpha_vlm=float(data.get("alpha_vlm", 0.35)),
        )
        cal.val_nll_tcn = data.get("val_nll_tcn")
        cal.val_nll_vlm_raw = data.get("val_nll_vlm_raw")
        cal.val_nll_vlm_cal = data.get("val_nll_vlm_cal")
        cal.val_nll_fused = data.get("val_nll_fused")
        return cal


def run_hybrid_entropy_gating(
    sample: VideoSample,
    frames: list[Image.Image],
    tcn_calibrated_logits: np.ndarray,
    tcn_ms_per_frame: float,
    vlm_engine: BaseVideoVLMEngine,
    id2name: dict[int, str],
    vlm_budget: float = 0.25,
    fusion_alpha_vlm: float = 0.35,
    clip_seconds: float = 4.0,
    clip_stride_seconds: float = 2.0,
    precomputed_vlm_preds: dict[int, ClipPrediction] | None = None,
    calibrator: HybridFusionCalibrator | None = None,
    alpha_override: float | None = None,
    history_conditioning: bool = False,
) -> HybridVideoOutput:
    """Execute calibrated entropy-gated escalation on one video and measure Effective Stream FPS.

    Passing `calibrator` uses validation-fitted `T_vlm` and `alpha_vlm` over calibrated log-probs
    instead of ad-hoc logit rescaling.
    """
    t_len, num_classes = tcn_calibrated_logits.shape
    tcn_probs = _softmax_2d(tcn_calibrated_logits)
    windows = extract_clip_windows(
        sample,
        clip_seconds=clip_seconds,
        stride_seconds=clip_stride_seconds,
        num_frames_per_clip=8,
    )

    budget = float(np.clip(vlm_budget, 0.0, 1.0))
    n_windows = len(windows)
    n_escalate = int(round(budget * n_windows)) if budget > 0.0 else 0
    if budget >= 1.0:
        n_escalate = n_windows

    uncertainty = score_window_uncertainty(tcn_probs, windows)
    if n_escalate > 0 and n_windows > 0:
        top_indices = np.argsort(-uncertainty)[:n_escalate].tolist()
        escalated_set = set(int(i) for i in top_indices)
    else:
        escalated_set = set()

    cal = calibrator or HybridFusionCalibrator(vlm_temperature=1.0, alpha_vlm=fusion_alpha_vlm)

    # Accumulate raw VLM logits over escalated windows (averaging cleanly across overlapping windows)
    vlm_logit_sum = np.zeros((t_len, num_classes), dtype=np.float32)
    vlm_logit_cnt = np.zeros((t_len, 1), dtype=np.float32)
    vlm_wall_ms = 0.0
    escalated_frames: list[int] = []

    sorted_ids = sorted(id2name.keys())
    tcn_pred_labels = [sorted_ids[int(i)] for i in np.argmax(tcn_probs, axis=-1)]

    for w in windows:
        if w.window_idx not in escalated_set:
            continue
        if precomputed_vlm_preds is not None and w.window_idx in precomputed_vlm_preds:
            pred = precomputed_vlm_preds[w.window_idx]
        else:
            clip_frames = [frames[min(idx, len(frames) - 1)] for idx in w.frame_indices]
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
            pred = vlm_engine.predict_clip(
                clip_frames, id2name=id2name, causal_history=causal_hist
            )
        vlm_wall_ms += float(pred.latency_ms)
        vlm_logit_sum[w.start_frame : w.end_frame] += pred.class_logits.astype(np.float32)[None, :]
        vlm_logit_cnt[w.start_frame : w.end_frame] += 1.0
        escalated_frames.append((w.start_frame + w.end_frame) // 2)

    fused_logits = _log_softmax_2d(tcn_calibrated_logits.astype(np.float32))
    has_vlm = vlm_logit_cnt[:, 0] > 0
    if np.any(has_vlm):
        vlm_avg = vlm_logit_sum[has_vlm] / vlm_logit_cnt[has_vlm]
        fused_logits[has_vlm] = cal.fuse_logits(
            tcn_cal_logits=tcn_calibrated_logits[has_vlm],
            vlm_raw_logits=vlm_avg,
            alpha_override=alpha_override,
        )

    fused_probs = _softmax_2d(fused_logits)
    sorted_ids = sorted(id2name.keys())
    pred_labels = [sorted_ids[int(i)] for i in np.argmax(fused_probs, axis=-1)]

    total_wall_ms = float(t_len) * float(tcn_ms_per_frame) + vlm_wall_ms
    effective_fps = float(t_len) / max(total_wall_ms / 1000.0, 1e-6)

    return HybridVideoOutput(
        video_id=sample.video_id,
        pred_labels=pred_labels,
        pred_probs=fused_probs,
        pred_logits=fused_logits,
        escalated_window_indices=sorted(escalated_set),
        escalated_frames=sorted(escalated_frames),
        vlm_calls=len(escalated_set),
        total_windows=n_windows,
        effective_fps=effective_fps,
        total_wall_ms=total_wall_ms,
    )
