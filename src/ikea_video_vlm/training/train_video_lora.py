"""Multi-frame Video-VLM LoRA fine-tuning (Qwen2.5-VL-3B on Colab L4).

Verified safeguards carried from Semantic_VLM v2:
  - Assistant-only `-100` loss masking (never backprop through prompt / vision tokens).
  - Transformers 5.x compatibility: uses `warmup_steps=int(...)` instead of removed `warmup_ratio`.
  - Calls `model.enable_input_require_grads()` with gradient checkpointing + PEFT.
  - Training occlusion augmentation uses RANDOM positions (strictly disjoint from the
    fixed `center_occlusion` test benchmark).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from ikea_video_vlm.config import ExperimentConfig
from ikea_video_vlm.data.ikea_asm import VideoSample, extract_clip_windows, load_video_frames
from ikea_video_vlm.data.video_perturbations import apply_video_perturbation
from ikea_video_vlm.models.video_vlm import build_video_clip_prompts
from ikea_video_vlm.schemas import ClipActionRecord


@dataclass
class ClipSFTExample:
    video_sample: VideoSample
    frame_indices: tuple[int, ...]
    action_id: int
    action_name: str
    is_transition: bool
    apply_random_occlusion: bool
    seed: int


def build_balanced_clip_sft_examples(
    samples: list[VideoSample],
    id2name: dict[int, str],
    clip_seconds: float,
    stride_seconds: float,
    max_clips: int,
    occlusion_aug_prob: float = 0.25,
    seed: int = 42,
) -> list[ClipSFTExample]:
    """Sample class-balanced 8-frame assembly clips for LoRA SFT."""
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[VideoSample, tuple[int, ...], int, bool]]] = {}
    for s in samples:
        for w in extract_clip_windows(
            s, clip_seconds=clip_seconds, stride_seconds=stride_seconds, num_frames_per_clip=8
        ):
            by_class.setdefault(w.majority_label, []).append(
                (s, w.frame_indices, w.majority_label, w.is_transition)
            )
    for bucket in by_class.values():
        rng.shuffle(bucket)

    selected: list[ClipSFTExample] = []
    class_keys = sorted(by_class.keys())
    cursors = {c: 0 for c in class_keys}
    while len(selected) < max_clips:
        progressed = False
        for c in class_keys:
            if len(selected) >= max_clips:
                break
            b = by_class[c]
            if cursors[c] < len(b):
                s, f_idx, aid, is_trans = b[cursors[c]]
                cursors[c] += 1
                selected.append(
                    ClipSFTExample(
                        video_sample=s,
                        frame_indices=f_idx,
                        action_id=aid,
                        action_name=id2name[aid],
                        is_transition=is_trans,
                        apply_random_occlusion=(rng.random() < occlusion_aug_prob),
                        seed=rng.randint(1, 10_000_000),
                    )
                )
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def train_video_vlm_lora(
    train_samples: list[VideoSample],
    val_samples: list[VideoSample],
    id2name: dict[int, str],
    cfg: ExperimentConfig,
) -> dict[str, Any]:
    """Run PEFT LoRA fine-tuning of Qwen2.5-VL-3B on multi-frame IKEA ASM clips."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

    train_clips = build_balanced_clip_sft_examples(
        samples=train_samples,
        id2name=id2name,
        clip_seconds=cfg.data.clip_seconds,
        stride_seconds=cfg.data.clip_stride_seconds,
        max_clips=cfg.lora.max_train_clips,
        occlusion_aug_prob=cfg.lora.occlusion_aug_prob,
        seed=cfg.seed,
    )
    val_clips = build_balanced_clip_sft_examples(
        samples=val_samples,
        id2name=id2name,
        clip_seconds=cfg.data.clip_seconds,
        stride_seconds=cfg.data.clip_stride_seconds,
        max_clips=min(80, max(16, cfg.lora.max_train_clips // 6)),
        occlusion_aug_prob=0.0,
        seed=cfg.seed + 1,
    )

    system_prompt, user_prompt = build_video_clip_prompts(id2name)
    processor = AutoProcessor.from_pretrained(cfg.models.vlm_model_id)
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "size") and isinstance(img_proc.size, dict):
            img_proc.size = {
                "shortest_edge": int(cfg.models.image_min_pixels),
                "longest_edge": int(cfg.models.image_max_pixels),
            }
        else:
            if hasattr(img_proc, "min_pixels"):
                img_proc.min_pixels = int(cfg.models.image_min_pixels)
            if hasattr(img_proc, "max_pixels"):
                img_proc.max_pixels = int(cfg.models.image_max_pixels)

    torch_dtype = getattr(torch, cfg.models.dtype, torch.bfloat16)
    base_model = AutoModelForImageTextToText.from_pretrained(
        cfg.models.vlm_model_id,
        dtype=torch_dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    if cfg.lora.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=list(cfg.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    class _ClipDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[ClipSFTExample]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> ClipSFTExample:
            return self.items[idx]

    def _collate(batch: list[ClipSFTExample]) -> dict[str, torch.Tensor]:
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        all_images: list[Any] = []

        for ex in batch:
            frames = load_video_frames(ex.video_sample, indices=ex.frame_indices)
            if ex.apply_random_occlusion:
                frames = apply_video_perturbation(
                    frames,
                    pert_type="center_occlusion",
                    params={"box_frac": 0.25, "random_position": True},
                    seed=ex.seed,
                )
            all_images.extend(frames)

            target_rec = ClipActionRecord(
                action_id=ex.action_id,
                action_name=ex.action_name,
                is_transition=ex.is_transition,
                reasoning=(
                    f"Worker transitions into {ex.action_name} during this clip."
                    if ex.is_transition
                    else f"Worker performs {ex.action_name} across this assembly clip."
                ),
            )
            user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in frames]
            user_content.append({"type": "text", "text": user_prompt})
            prompt_msgs = [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": user_content},
            ]
            full_msgs = prompt_msgs + [
                {"role": "assistant", "content": [{"type": "text", "text": target_rec.to_json()}]}
            ]
            prompt_texts.append(
                processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            )
            full_texts.append(
                processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            )

        enc = processor(text=full_texts, images=all_images, padding=True, return_tensors="pt")
        prompt_enc = processor(text=prompt_texts, images=all_images, padding=True, return_tensors="pt")

        labels = enc["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        # Mask out system + vision + user prompt tokens so loss trains ONLY assistant JSON output
        for i in range(len(batch)):
            if pad_id is not None:
                p_len = int((prompt_enc["input_ids"][i] != pad_id).sum().item())
            else:
                p_len = int(prompt_enc["input_ids"].shape[1])
            labels[i, :p_len] = -100
        enc["labels"] = labels
        return enc

    eff_batch = max(1, cfg.lora.per_device_train_batch_size * cfg.lora.gradient_accumulation_steps)
    total_steps = max(1, (len(train_clips) * cfg.lora.num_train_epochs) // eff_batch)
    warmup_steps = max(1, int(round(total_steps * cfg.lora.warmup_ratio)))

    out_dir = Path(cfg.lora.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(out_dir / "trainer_runs"),
        num_train_epochs=cfg.lora.num_train_epochs,
        per_device_train_batch_size=cfg.lora.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.lora.gradient_accumulation_steps,
        learning_rate=cfg.lora.learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=cfg.lora.weight_decay,
        bf16=cfg.lora.bf16 and torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="epoch" if val_clips else "no",
        save_strategy="no",
        remove_unused_columns=False,
        report_to=[],
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=_ClipDataset(train_clips),
        eval_dataset=_ClipDataset(val_clips) if val_clips else None,
        data_collator=_collate,
    )
    train_out = trainer.train()
    eval_metrics = trainer.evaluate() if val_clips else {}

    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))

    summary = {
        "model_id": cfg.models.vlm_model_id,
        "lora_r": cfg.lora.r,
        "lora_alpha": cfg.lora.lora_alpha,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / max(1, total), 4),
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "occlusion_aug_prob": cfg.lora.occlusion_aug_prob,
        "train_loss": round(float(train_out.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", -1.0)), 4),
        "output_dir": str(out_dir),
    }
    (out_dir / "lora_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
