"""Evaluation metrics and visualizations for temporal action segmentation."""

from .plots import (
    plot_action_gantt_comparison,
    plot_pareto_f1_vs_fps,
    plot_robustness_and_fewshot,
)
from .temporal_metrics import (
    TemporalEvalReport,
    compute_edit_score,
    compute_multiclass_ece,
    evaluate_video_predictions,
    match_segments_at_iou,
    segment_temporal_iou,
)

__all__ = [
    "TemporalEvalReport",
    "compute_edit_score",
    "compute_multiclass_ece",
    "evaluate_video_predictions",
    "match_segments_at_iou",
    "plot_action_gantt_comparison",
    "plot_pareto_f1_vs_fps",
    "plot_robustness_and_fewshot",
    "segment_temporal_iou",
]
