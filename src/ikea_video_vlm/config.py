"""Typed YAML configuration loader for IKEA ASM Video-VLM experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/ikea_asm_raw"
    processed_dir: str = "data/processed"
    features_dir: str = "outputs/features"
    camera_view: str = "dev3"
    sample_fps: float = 2.0
    clip_seconds: float = 4.0
    clip_stride_seconds: float = 2.0
    unseen_product: str = "Lack_TV_Bench"
    few_shot_k_grid: list[int] = field(default_factory=lambda: [0, 5, 10, 25])


@dataclass
class ModelConfig:
    siglip_model_id: str = "google/siglip2-base-patch16-224"
    vlm_model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    dtype: str = "bfloat16"
    image_min_pixels: int = 65536
    image_max_pixels: int = 196608
    max_new_tokens: int = 128
    temperature: float = 0.0


@dataclass
class TCNConfig:
    num_stages: int = 2
    num_layers: int = 6
    hidden_dim: int = 96
    dropout: float = 0.25
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    epochs: int = 40
    tmse_weight: float = 0.15
    class_weighted_ce: bool = True


@dataclass
class HybridConfig:
    vlm_budget_grid: list[float] = field(default_factory=lambda: [0.0, 0.10, 0.25, 0.50, 1.0])
    fusion_alpha_vlm: float = 0.35
    fit_calibrator_on_val: bool = True
    max_val_calibration_videos: int = 8


@dataclass
class LoRAConfig:
    output_dir: str = "outputs/lora_adapter"
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    learning_rate: float = 1.0e-4
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_train_clips: int = 600
    occlusion_aug_prob: float = 0.25
    bf16: bool = True
    gradient_checkpointing: bool = True


@dataclass
class PerturbationSpec:
    name: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RobustnessConfig:
    perturbations: list[PerturbationSpec] = field(default_factory=list)


@dataclass
class OutputConfig:
    results_dir: str = "outputs/benchmark"
    plots_dir: str = "outputs/plots"


@dataclass
class ExperimentConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    tcn: TCNConfig = field(default_factory=TCNConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)


def load_config(path: str | Path = "configs/default.yaml") -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    rob = raw.get("robustness", {})
    perts = [PerturbationSpec(**p) for p in rob.get("perturbations", [])]
    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        data=DataConfig(**raw.get("data", {})),
        models=ModelConfig(**raw.get("models", {})),
        tcn=TCNConfig(**raw.get("tcn", {})),
        hybrid=HybridConfig(**raw.get("hybrid", {})),
        lora=LoRAConfig(**raw.get("lora", {})),
        robustness=RobustnessConfig(perturbations=perts),
        outputs=OutputConfig(**raw.get("outputs", {})),
    )
