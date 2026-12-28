"""Causal (Streaming Online) vs. Bidirectional (Offline) MS-TCN-lite + Temperature Scaling.

Architecture highlights:
  - When `causal=True`, every dilated 1D convolution applies STRICT left-only padding
    `(2 * dilation, 0)` for `kernel_size=3`. Thus prediction at frame `t` has ZERO
    dependency on future frames `t' > t` (verified by unit tests!).
  - When `causal=False`, symmetric padding gives the offline bidirectional upper bound.
  - Truncated MSE (TMSE) smoothing loss penalizes noisy frame-to-frame label jitter,
    directly boosting Edit Score and Segmental F1@25.
  - Post-hoc TemperatureScaler calibrates System-1 multiclass logits on `val` so
    predictive entropy reliably triggers System-2 VLM escalations.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResidualLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        dropout: float = 0.25,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.causal = bool(causal)
        self.conv_dilated = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=0 if self.causal else self.dilation,
            dilation=self.dilation,
        )
        self.conv_1x1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            # Strict left-only replicate padding: depends ONLY on t=0..t (zero future leakage),
            # while avoiding zero-padding boundary artifacts on long sequences.
            h = F.pad(x, (2 * self.dilation, 0), mode="replicate")
        else:
            h = x
        out = F.relu(self.conv_dilated(h))
        out = self.conv_1x1(out)
        out = self.dropout(out)
        return x + out


class SingleStageTCN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 6,
        dropout: float = 0.25,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.conv_in = nn.Conv1d(in_dim, hidden_dim, kernel_size=1)
        self.layers = nn.ModuleList(
            [
                DilatedResidualLayer(
                    channels=hidden_dim,
                    dilation=2 ** i,
                    dropout=dropout,
                    causal=causal,
                )
                for i in range(num_layers)
            ]
        )
        self.conv_out = nn.Conv1d(hidden_dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for layer in self.layers:
            h = layer(h)
        return self.conv_out(h)


class MultiStageTCN(nn.Module):
    """Lightweight MS-TCN-lite (<1M params) operating on [B, D, T] frame embeddings."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        num_stages: int = 2,
        num_layers: int = 6,
        hidden_dim: int = 96,
        dropout: float = 0.25,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.num_stages = num_stages
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.causal = causal

        self.stage1 = SingleStageTCN(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=dropout,
            causal=causal,
        )
        self.refinement_stages = nn.ModuleList(
            [
                SingleStageTCN(
                    in_dim=num_classes,
                    hidden_dim=hidden_dim,
                    num_classes=num_classes,
                    num_layers=num_layers,
                    dropout=dropout,
                    causal=causal,
                )
                for _ in range(max(0, num_stages - 1))
            ]
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass returning list of stage logits, each shaped [B, C, T]."""
        out = self.stage1(x)
        outputs = [out]
        for stage in self.refinement_stages:
            out = stage(F.softmax(out, dim=1))
            outputs.append(out)
        return outputs

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def tmse_smoothing_loss(
    logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    clamp_val: float = 4.0,
) -> torch.Tensor:
    """Truncated MSE temporal smoothness loss (Farha & Gall, CVPR 2019 MS-TCN).

    Args:
        logits: [B, C, T] unnormalized class logits.
        mask: Optional [B, T] boolean/float mask for valid frames.
        clamp_val: Truncation threshold on log-prob differences so true transitions aren't over-penalized.
    """
    if logits.shape[-1] <= 1:
        return logits.new_tensor(0.0)
    log_probs = F.log_softmax(logits, dim=1)
    diff = log_probs[:, :, 1:] - log_probs[:, :, :-1].detach()
    sq = torch.clamp(diff, min=-clamp_val, max=clamp_val).pow(2).mean(dim=1)  # [B, T-1]
    if mask is not None:
        pair_mask = (mask[:, 1:] * mask[:, :-1]).float()
        return (sq * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)
    return sq.mean()


class TemperatureScaler:
    """Post-hoc multiclass temperature scaling fit on validation logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(max(0.05, temperature))

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        """Optimize scalar T > 0 to minimize multiclass cross-entropy (NLL) on val."""
        if len(val_labels) == 0:
            self.temperature = 1.0
            return self.temperature
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.long)
        log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            temp = torch.exp(log_t).clamp(min=0.1, max=10.0)
            loss = F.cross_entropy(logits_t / temp, labels_t)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(torch.exp(log_t).clamp(min=0.1, max=10.0).item())
        return self.temperature

    def scale_logits(self, logits: np.ndarray) -> np.ndarray:
        return (np.asarray(logits, dtype=np.float32) / self.temperature).astype(np.float32)

    def predict_probs(self, logits: np.ndarray) -> np.ndarray:
        scaled = self.scale_logits(logits)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)
