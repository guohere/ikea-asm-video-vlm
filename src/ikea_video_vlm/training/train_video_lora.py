"""Multi-frame Video-VLM LoRA fine-tuning (Qwen3-VL-4B-Instruct on Colab L4).

Includes Research Idea #1 methodological upgrades:
  1. History-Conditioned Prompting: injects strictly causal System-1 past action history
     (`frames < window.start_frame`, ZERO future leakage) into both training & inference.
     Using noisy System-1 causal predictions during training prevents exposure bias.
  2. Decision-Token-Weighted SFT (`TokenWeightedTrainer`): counters JSON template-token
     loss dilution by weighting `action_id` tokens by `decision_token_weight` (default 10.0)
     and `action_name` tokens by `action_name_token_weight` (default 3.0).
  3. Multimodal Vision-Projector Adaptation: dynamically includes Qwen3-VL's vision-language
     `merger` linear layers alongside LLM attention projections when `adapt_vision_projector=True`.

Verified Transformers 5.x safeguards:
  - Assistant-only `-100` loss masking.
  - `warmup_steps=int(...)` (never removed `warmup_ratio`).
  - `enable_input_require_grads()` with gradient checkpointing + PEFT.
  - Disjoint random-position occlusion augmentation during training.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import torch
import torch.nn.functional as F

from ikea_video_vlm.config import ExperimentConfig
from ikea_video_vlm.data.ikea_asm import VideoSample, extract_clip_windows, load_video_frames
from ikea_video_vlm.data.video_perturbations import apply_video_perturbation
from ikea_video_vlm.models.video_vlm import (
    build_video_clip_prompts,
    format_causal_history_summary,
)
from ikea_video_vlm.schemas import ClipActionRecord


@dataclass
class ClipSFTExample:
    video_sample: VideoSample
    start_frame: int
    end_frame: int
    frame_indices: tuple[int, ...]
    action_id: int
    action_name: str
    is_transition: bool
    apply_random_occlusion: bool
    seed: int
    causal_history: str | None = None


def compute_decision_token_weights(
    input_ids: list[int],
    prompt_len: int,
    tokenizer: Any,
    decision_weight: float = 10.0,
    action_name_weight: float = 3.0,
) -> list[float]:
    """Assign per-token loss weights for a single assistant JSON sequence.

    - Prompt tokens `[0, prompt_len)` receive `0.0` (masked by `-100` anyway).
    - The `action_id` integer value token(s) after `"action_id":` receive `decision_weight`.
    - Tokens inside `"action_name": "<name>"` receive `action_name_weight`.
    - Remaining assistant JSON tokens receive `1.0`.
    """
    n = len(input_ids)
    weights = [0.0] * n
    if prompt_len >= n:
        return weights

    decoded_so_far = ""
    in_action_id_val = False
    passed_action_id = False
    in_action_name_val = False
    passed_action_name = False

    for pos in range(prompt_len, n):
        tok_text = tokenizer.decode([input_ids[pos]])
        w = 1.0

        if not passed_action_id:
            if not in_action_id_val and "action_id" in decoded_so_far and ":" in decoded_so_far:
                in_action_id_val = True
            if in_action_id_val:
                if any(ch.isdigit() for ch in tok_text):
                    w = float(decision_weight)
                if "," in tok_text or (w == 1.0 and any(ch.isdigit() for ch in decoded_so_far.split(":")[-1])):
                    in_action_id_val = False
                    passed_action_id = True
        elif not passed_action_name:
            if not in_action_name_val and "action_name" in decoded_so_far and decoded_so_far.count(":") >= 2:
                in_action_name_val = True
            if in_action_name_val:
                if "," in tok_text:
                    in_action_name_val = False
                    passed_action_name = True
                elif tok_text.strip() not in {"", '"', '":', ':"', ":"}:
                    w = float(action_name_weight)

        weights[pos] = w
        decoded_so_far += tok_text

    return weights


def build_balanced_clip_sft_examples(
    samples: list[VideoSample],
    id2name: dict[int, str],
    clip_seconds: float,
    stride_seconds: float,
    max_clips: int,
    occlusion_aug_prob: float = 0.25,
    seed: int = 42,
    history_conditioning: bool = False,
    system1_preds_by_video: dict[str, list[int]] | None = None,
    history_dropout_prob: float = 0.0,
    use_gt_history_fallback: bool = True,
) -> list[ClipSFTExample]:
    """Sample class-balanced 8-frame assembly clips (optionally with strictly causal past history)."""
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[VideoSample, int, int, tuple[int, ...], int, bool]]] = {}
    for s in samples:
        for w in extract_clip_windows(
            s, clip_seconds=clip_seconds, stride_seconds=stride_seconds, num_frames_per_clip=8
        ):
            by_class.setdefault(w.majority_label, []).append(
                (s, w.start_frame, w.end_frame, w.frame_indices, w.majority_label, w.is_transition)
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
                s, start_f, end_f, f_idx, aid, is_trans = b[cursors[c]]
                cursors[c] += 1

                causal_hist: str | None = None
                if history_conditioning:
                    # Strictly use past frames ONLY (< start_f): zero future leakage!
                    # Scheduled-sampling history dropout forces the VLM to still rely on visual frames
                    # when System-1 history is absent or noisy.
                    if history_dropout_prob > 0.0 and rng.random() < history_dropout_prob:
                        causal_hist = None
                    else:
                        sys1_seq = (system1_preds_by_video or {}).get(s.video_id)
                        if sys1_seq is not None and (not use_gt_history_fallback or rng.random() < 0.75):
                            past_labels = list(sys1_seq[:start_f])
                        else:
                            past_labels = list(s.frame_labels[:start_f])
                        causal_hist = format_causal_history_summary(
                            past_frame_labels=past_labels,
                            id2name=id2name,
                            fps=s.fps,
                            max_segments=6,
                        )

                selected.append(
                    ClipSFTExample(
                        video_sample=s,
                        start_frame=start_f,
                        end_frame=end_f,
                        frame_indices=f_idx,
                        action_id=aid,
                        action_name=id2name[aid],
                        is_transition=is_trans,
                        apply_random_occlusion=(rng.random() < occlusion_aug_prob),
                        seed=rng.randint(1, 10_000_000),
                        causal_history=causal_hist,
                    )
                )
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def _discover_lora_target_modules(
    base_model: Any,
    base_targets: list[str],
    adapt_vision_projector: bool = True,
) -> list[str]:
    """Include vision-language merger linear layers alongside LLM attention projections if present."""
    targets = list(base_targets)
    if not adapt_vision_projector:
        return targets
    discovered: set[str] = set()
    for name, mod in base_model.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(
            kw in name.lower() for kw in ("merger", "mm_projector", "multi_modal_projector")
        ):
            leaf = name.split(".")[-1]
            discovered.add(leaf)
    for leaf in sorted(discovered):
        if leaf not in targets:
            targets.append(leaf)
    return targets


def train_video_vlm_lora(
    train_samples: list[VideoSample],
    val_samples: list[VideoSample],
    id2name: dict[int, str],
    cfg: ExperimentConfig,
    history_conditioning: bool = False,
    decision_token_weight: float = 1.0,
    action_name_token_weight: float = 1.0,
    adapt_vision_projector: bool = False,
    system1_preds_by_video: dict[str, list[int]] | None = None,
    history_dropout_prob: float = 0.0,
    use_gt_history_fallback: bool = True,
    output_dir_override: str | None = None,
) -> dict[str, Any]:
    """Run PEFT LoRA fine-tuning of Qwen3-VL-4B-Instruct on multi-frame assembly clips."""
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
        history_conditioning=history_conditioning,
        system1_preds_by_video=system1_preds_by_video,
        history_dropout_prob=history_dropout_prob,
        use_gt_history_fallback=use_gt_history_fallback,
    )
    val_clips = build_balanced_clip_sft_examples(
        samples=val_samples,
        id2name=id2name,
        clip_seconds=cfg.data.clip_seconds,
        stride_seconds=cfg.data.clip_stride_seconds,
        max_clips=min(80, max(16, cfg.lora.max_train_clips // 6)),
        occlusion_aug_prob=0.0,
        seed=cfg.seed + 1,
        history_conditioning=history_conditioning,
        system1_preds_by_video=system1_preds_by_video,
        history_dropout_prob=0.0,
        use_gt_history_fallback=use_gt_history_fallback,
    )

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

    target_modules = _discover_lora_target_modules(
        base_model,
        base_targets=list(cfg.lora.target_modules),
        adapt_vision_projector=adapt_vision_projector,
    )
    lora_cfg = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    use_token_weights = (decision_token_weight > 1.001) or (action_name_token_weight > 1.001)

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

            system_prompt, user_prompt = build_video_clip_prompts(
                id2name, causal_history=ex.causal_history
            )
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

        token_weights = torch.zeros_like(labels, dtype=torch.float32)
        for i in range(len(batch)):
            if pad_id is not None:
                p_len = int((prompt_enc["input_ids"][i] != pad_id).sum().item())
            else:
                p_len = int(prompt_enc["input_ids"].shape[1])
            labels[i, :p_len] = -100
            if use_token_weights:
                w_list = compute_decision_token_weights(
                    input_ids=enc["input_ids"][i].tolist(),
                    prompt_len=p_len,
                    tokenizer=processor.tokenizer,
                    decision_weight=decision_token_weight,
                    action_name_weight=action_name_token_weight,
                )
                token_weights[i] = torch.tensor(w_list, dtype=torch.float32)
                token_weights[i][labels[i] == -100] = 0.0
            else:
                token_weights[i] = (labels[i] != -100).float()

        enc["labels"] = labels
        if use_token_weights:
            enc["token_weights"] = token_weights
        return enc

    class _TokenWeightedTrainer(Trainer):
        """Custom Trainer implementing decision-token-weighted causal LM cross-entropy."""

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            tok_weights = inputs.pop("token_weights", None)
            labels = inputs.get("labels")
            outputs = model(**inputs)
            if tok_weights is None or labels is None:
                loss = outputs.loss
                return (loss, outputs) if return_outputs else loss

            logits = outputs.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            shift_weights = tok_weights[:, 1:].contiguous().to(shift_logits.device)

            per_tok_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(shift_labels)

            valid = (shift_labels != -100).float()
            eff_w = shift_weights * valid
            loss = (per_tok_loss * eff_w).sum() / eff_w.sum().clamp(min=1.0)
            return (loss, outputs) if return_outputs else loss

    eff_batch = max(1, cfg.lora.per_device_train_batch_size * cfg.lora.gradient_accumulation_steps)
    total_steps = max(1, (len(train_clips) * cfg.lora.num_train_epochs) // eff_batch)
    warmup_steps = max(1, int(round(total_steps * cfg.lora.warmup_ratio)))

    out_dir = Path(output_dir_override or cfg.lora.output_dir)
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

    trainer_cls = _TokenWeightedTrainer if use_token_weights else Trainer
    trainer = trainer_cls(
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
        "target_modules": target_modules,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / max(1, total), 4),
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "occlusion_aug_prob": cfg.lora.occlusion_aug_prob,
        "history_conditioning": bool(history_conditioning),
        "history_dropout_prob": float(history_dropout_prob),
        "oof_system1_history_only": bool(not use_gt_history_fallback and system1_preds_by_video is not None),
        "decision_token_weight": float(decision_token_weight),
        "action_name_token_weight": float(action_name_token_weight),
        "adapt_vision_projector": bool(adapt_vision_projector),
        "train_loss": round(float(train_out.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", -1.0)), 4),
        "output_dir": str(out_dir),
    }
    (out_dir / "lora_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
