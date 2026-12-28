"""Core models for IKEA ASM Streaming Video-VLM Lab."""

from .hybrid_gating import (
    HybridFusionCalibrator,
    HybridVideoOutput,
    compute_normalized_entropy,
    run_hybrid_entropy_gating,
    score_window_uncertainty,
)
from .siglip_extractor import (
    FrameFeatureOutput,
    HFSigLIPFrameExtractor,
    MockSigLIPFrameExtractor,
    extract_or_load_video_features,
)
from .temporal_tcn import (
    DilatedResidualLayer,
    MultiStageTCN,
    SingleStageTCN,
    TemperatureScaler,
    tmse_smoothing_loss,
)
from .video_vlm import (
    ClipPrediction,
    MockVideoVLMEngine,
    QwenVideoVLMEngine,
    build_video_clip_prompts,
    format_causal_history_summary,
)

__all__ = [
    "ClipPrediction",
    "DilatedResidualLayer",
    "FrameFeatureOutput",
    "HFSigLIPFrameExtractor",
    "HybridFusionCalibrator",
    "HybridVideoOutput",
    "MockSigLIPFrameExtractor",
    "MockVideoVLMEngine",
    "MultiStageTCN",
    "QwenVideoVLMEngine",
    "SingleStageTCN",
    "TemperatureScaler",
    "build_video_clip_prompts",
    "compute_normalized_entropy",
    "extract_or_load_video_features",
    "format_causal_history_summary",
    "run_hybrid_entropy_gating",
    "score_window_uncertainty",
    "tmse_smoothing_loss",
]
