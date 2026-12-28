"""Publication-grade temporal action segmentation plots for README and RESULTS.md.

Generates:
  1. Action Timeline Gantt Comparison (`timeline_gantt.png`) — GT vs. model timelines.
  2. Accuracy vs. Streaming Throughput Pareto Curve (`pareto_f1_vs_fps.png`).
  3. Factory-Floor Robustness & Unseen-Product Few-Shot Curves (`robustness_and_fewshot.png`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ikea_video_vlm.schemas import collapse_frame_labels_to_segments


def _build_color_map(action_ids: Sequence[int], na_id: int = 0) -> dict[int, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("tab20")
    colors: dict[int, tuple[float, float, float, float]] = {}
    non_na = [aid for aid in sorted(set(action_ids)) if aid != na_id]
    colors[na_id] = (0.88, 0.89, 0.91, 1.0)
    for idx, aid in enumerate(non_na):
        colors[aid] = cmap(idx % 20)
    return colors


def plot_action_gantt_comparison(
    video_id: str,
    timelines: Mapping[str, Sequence[int]],
    id2name: dict[int, str],
    fps: float,
    output_path: str | Path,
    na_id: int = 0,
    escalated_frames: Sequence[int] | None = None,
) -> Path:
    """Render horizontal color-coded action timeline bars comparing GT against methods."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_ids: list[int] = []
    max_frames = 1
    for seq in timelines.values():
        all_ids.extend(int(x) for x in seq)
        max_frames = max(max_frames, len(seq))
    color_map = _build_color_map(all_ids, na_id=na_id)

    row_names = list(timelines.keys())
    n_rows = len(row_names)
    fig, ax = plt.subplots(figsize=(12, max(3.4, 0.85 * n_rows + 1.6)), dpi=160)

    for row_idx, name in enumerate(row_names):
        y_pos = n_rows - 1 - row_idx
        segs = collapse_frame_labels_to_segments(
            list(timelines[name]), id2name=id2name, fps=fps, ignore_class_ids=set()
        )
        for seg in segs:
            ax.barh(
                y=y_pos,
                width=seg.duration_sec,
                left=seg.start_sec,
                height=0.58,
                color=color_map.get(seg.action_id, (0.5, 0.5, 0.5, 1.0)),
                edgecolor="white",
                linewidth=0.6,
            )

    if escalated_frames:
        esc_row_idx = next(
            (i for i, name in enumerate(row_names) if "hybrid" in name.lower()),
            n_rows - 1,
        )
        esc_y = (n_rows - 1 - esc_row_idx) + 0.36
        esc_times = [f / max(fps, 1e-6) for f in escalated_frames]
        ax.scatter(
            esc_times,
            [esc_y] * len(esc_times),
            marker="v",
            s=26,
            color="#d62728",
            zorder=5,
            label="VLM Escalated Window",
        )

    ax.set_yticks(list(range(n_rows)))
    ax.set_yticklabels(list(reversed(row_names)), fontsize=10, fontweight="bold")
    ax.set_xlim(0, max_frames / max(fps, 1e-6))
    ax.set_xlabel("Video Time (seconds)", fontsize=10)
    ax.set_title(f"Temporal Action Timeline Comparison — {video_id}", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Compact legend of present action classes
    present_ids = sorted(set(all_ids))
    handles = [
        mpatches.Patch(color=color_map[aid], label=f"{aid}: {id2name.get(aid, str(aid))[:26]}")
        for aid in present_ids[:12]
    ]
    if escalated_frames:
        handles.append(
            plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="#d62728", markersize=7, label="VLM Escalation")
        )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=min(4, max(2, len(handles))),
        fontsize=8.2,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pareto_f1_vs_fps(
    pareto_rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    offline_reference: Mapping[str, Any] | None = None,
) -> Path:
    """Plot System-1/System-2 Pareto frontier: Segmental F1@25 & Edit Score vs. Effective Stream FPS."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    sorted_rows = sorted(pareto_rows, key=lambda r: float(r["effective_fps"]))
    fps_vals = [float(r["effective_fps"]) for r in sorted_rows]
    f1_25_vals = [float(r["f1_25"]) for r in sorted_rows]
    edit_vals = [float(r["edit_score"]) for r in sorted_rows]
    budgets = [float(r.get("vlm_call_rate", 0.0)) * 100.0 for r in sorted_rows]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160)
    ax.plot(fps_vals, f1_25_vals, marker="o", linewidth=2.2, markersize=7, color="#1f77b4", label="Segmental F1@25 (%)")
    ax.plot(fps_vals, edit_vals, marker="s", linewidth=2.0, linestyle="--", markersize=6.5, color="#ff7f0e", label="Edit Score (%)")

    for x, y, b in zip(fps_vals, f1_25_vals, budgets):
        ax.annotate(
            f"{b:.0f}% VLM",
            (x, y),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1f77b4",
        )

    if offline_reference is not None:
        ax.axhline(
            float(offline_reference["f1_25"]),
            color="#2ca02c",
            linestyle=":",
            linewidth=1.8,
            label=f"Offline Bidirectional TCN Upper Bound (F1@25={offline_reference['f1_25']:.1f}%)",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Effective Stream Throughput (FPS, log scale) — Higher is Faster", fontsize=10)
    ax.set_ylabel("Temporal Segmentation Score (%)", fontsize=10)
    ax.set_title("System-1 (Causal TCN) + System-2 (Qwen3-VL-4B) Streaming Pareto Frontier", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_robustness_and_fewshot(
    robustness_rows: Sequence[Mapping[str, Any]],
    fewshot_rows: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Two-panel figure: Left = Factory-floor perturbation robustness; Right = Unseen-product few-shot curve."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    # Panel A: Grouped bar chart for perturbations
    ax0 = axes[0]
    if robustness_rows:
        perts = list(dict.fromkeys(str(r["perturbation"]) for r in robustness_rows))
        methods = list(dict.fromkeys(str(r["method"]) for r in robustness_rows))
        x = np.arange(len(perts))
        width = 0.72 / max(1, len(methods))
        for m_idx, m in enumerate(methods):
            vals = []
            for p in perts:
                match = [r for r in robustness_rows if r["method"] == m and r["perturbation"] == p]
                vals.append(float(match[0]["f1_25"]) if match else 0.0)
            offset = (m_idx - (len(methods) - 1) / 2.0) * width
            ax0.bar(x + offset, vals, width=width * 0.92, label=m)
        ax0.set_xticks(x)
        ax0.set_xticklabels(perts, rotation=15, ha="right", fontsize=9)
        ax0.set_ylabel("Segmental F1@25 (%)", fontsize=10)
        ax0.set_title("Factory-Floor Video Perturbation Robustness", fontsize=11, fontweight="bold")
        ax0.grid(axis="y", linestyle="--", alpha=0.35)
        ax0.legend(fontsize=8.5)
    else:
        ax0.text(0.5, 0.5, "No robustness data", ha="center", va="center")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel B: Unseen-product K-shot adaptation curve
    ax1 = axes[1]
    if fewshot_rows:
        sorted_fs = sorted(fewshot_rows, key=lambda r: int(r["k_shots"]))
        ks = [int(r["k_shots"]) for r in sorted_fs]
        f1_25s = [float(r["f1_25"]) for r in sorted_fs]
        mofs = [float(r["mof_acc"]) for r in sorted_fs]
        edits = [float(r["edit_score"]) for r in sorted_fs]
        ax1.plot(ks, f1_25s, marker="o", linewidth=2.2, label="Segmental F1@25 (%)")
        ax1.plot(ks, edits, marker="s", linewidth=2.0, linestyle="--", label="Edit Score (%)")
        ax1.plot(ks, mofs, marker="^", linewidth=1.8, linestyle=":", label="Frame MoF Acc (%)")
        ax1.set_xticks(ks)
        ax1.set_xlabel("Labeled Support Clips on Unseen Product (K-shot)", fontsize=10)
        ax1.set_ylabel("Score (%)", fontsize=10)
        unseen_name = sorted_fs[0].get("unseen_product", "Unseen Product")
        ax1.set_title(f"New-Station / Unseen-Product Adaptation ({unseen_name})", fontsize=11, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8.5)
    else:
        ax1.text(0.5, 0.5, "No few-shot data", ha="center", va="center")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
