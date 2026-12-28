"""Multi-frame Video-VLM engine (Qwen2.5-VL-3B GPU + deterministic CPU mock).

Key design guarantees (carried from Semantic_VLM v2 audit):
  - `action_id` is ALWAYS the FIRST JSON key so single-pass `output_scores=True` extracts
    class token probabilities cleanly without a conflicting second prompt.
  - When loading a LoRA adapter, `model.merge_and_unload()` is ALWAYS called before
    latency benchmarking so runtime reflects deployed throughput.
  - `max_new_tokens=128` avoids JSON truncation while EOS still stops early (~45-70 tokens).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Protocol

import numpy as np
from PIL import Image

from ikea_video_vlm.data.ikea_asm import _ACTION_VISUAL_SPEC
from ikea_video_vlm.schemas import (
    ClipActionRecord,
    collapse_frame_labels_to_segments,
    parse_clip_action_json,
)


@dataclass
class ClipPrediction:
    action_id: int
    action_name: str
    is_transition: bool
    reasoning: str
    class_logits: np.ndarray  # [C] float32
    class_probs: np.ndarray   # [C] float32
    schema_valid: bool
    strict_json: bool
    raw_text: str
    latency_ms: float
    logprob_debug: dict[str, Any] = field(default_factory=dict)


def format_causal_history_summary(
    past_frame_labels: list[int],
    id2name: dict[int, str],
    fps: float = 2.0,
    max_segments: int = 6,
) -> str:
    """Compress strictly past frames [0, start_frame) into a compact causal step timeline.

    Guarantees ZERO future lookahead: callers must pass ONLY `labels[:window.start_frame]`.
    """
    if not past_frame_labels:
        return "None (start of assembly session)."
    segs = collapse_frame_labels_to_segments(
        past_frame_labels, id2name=id2name, fps=fps, ignore_class_ids=set()
    )
    recent = segs[-max_segments:]
    parts = [
        f"{s.start_sec:.1f}s-{s.end_sec:.1f}s: {s.action_name} (id={s.action_id})"
        for s in recent
    ]
    elapsed = len(past_frame_labels) / max(fps, 1e-6)
    return f"Elapsed {elapsed:.1f}s | Recent steps: " + " -> ".join(parts)


class BaseVideoVLMEngine(Protocol):
    def predict_clip(
        self,
        frames: list[Image.Image],
        id2name: dict[int, str],
        causal_history: str | None = None,
    ) -> ClipPrediction: ...


def build_video_clip_prompts(
    id2name: dict[int, str],
    causal_history: str | None = None,
) -> tuple[str, str]:
    """Construct compact multi-frame assembly action prompts with `action_id` as FIRST key."""
    vocab_lines = "\n".join(f"  {k}: {v}" for k, v in sorted(id2name.items()))
    system_prompt = (
        "You are an expert industrial assembly video analyst. "
        "Inspect the chronological sequence of overhead frames from a tabletop mechanical assembly workstation "
        "(a worker assembling or reworking parts of a toy vehicle) and identify the primary atomic action occurring across the clip. "
        "If prior causal workstation history is provided, use it as temporal context while trusting the current visual frames if an action changes or transitions. "
        "Respond ONLY with a single compact valid JSON object—no markdown fences, no extra prose."
    )
    first_non_na_id = next((k for k in sorted(id2name.keys()) if k != 0), 0)
    first_non_na_name = id2name[first_non_na_id]
    history_block = (
        f"\nPrior causal workstation history (strictly before this clip, may contain System-1 noise):\n"
        f"  {causal_history}\n"
        if causal_history is not None
        else ""
    )
    user_prompt = (
        "Classify the primary assembly action shown across these chronological frames.\n"
        "Allowed action_id vocabulary:\n"
        f"{vocab_lines}\n"
        f"{history_block}\n"
        "Return ONLY raw JSON with these exact keys in this exact order:\n"
        "- action_id: integer from the allowed vocabulary above (MUST BE FIRST KEY)\n"
        "- action_name: exact string name matching action_id\n"
        "- is_transition: boolean (true if the worker switches between two actions inside this clip)\n"
        "- reasoning: concise visual explanation (max 20 words)\n\n"
        f'Example format: {{"action_id": {first_non_na_id}, "action_name": "{first_non_na_name}", "is_transition": false, "reasoning": "Worker aligns and fits component onto the vehicle assembly."}}\n'
        "Output ONLY raw JSON:"
    )
    return system_prompt, user_prompt


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


class QwenVideoVLMEngine:
    """Real multi-frame VLM engine (Qwen3-VL-4B-Instruct / Qwen2.5-VL / Qwen3.5) with single-pass logprob extraction."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        lora_adapter_dir: str | None = None,
        dtype: str = "bfloat16",
        image_min_pixels: int = 65536,
        image_max_pixels: int = 196608,
        max_new_tokens: int = 128,
        merge_lora: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        torch_dtype = getattr(torch, dtype, torch.bfloat16)

        self.processor = AutoProcessor.from_pretrained(model_id)
        # Set bounded visual token resolution cleanly without deprecation warnings on Transformers 5.x
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is not None:
            if hasattr(img_proc, "size") and isinstance(img_proc.size, dict):
                img_proc.size = {
                    "shortest_edge": int(image_min_pixels),
                    "longest_edge": int(image_max_pixels),
                }
            else:
                if hasattr(img_proc, "min_pixels"):
                    img_proc.min_pixels = int(image_min_pixels)
                if hasattr(img_proc, "max_pixels"):
                    img_proc.max_pixels = int(image_max_pixels)

        base_model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
        if lora_adapter_dir:
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(base_model, lora_adapter_dir)
            self.model = peft_model.merge_and_unload() if merge_lora else peft_model
        else:
            self.model = base_model
        self.model.eval()
        self.tokenizer = self.processor.tokenizer

    def _extract_action_logits_from_scores(
        self,
        gen_ids: list[int],
        scores: tuple[Any, ...],
        id2name: dict[int, str],
        parsed_action_id: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Extract class log-probabilities at the generated `action_id` value token step."""
        torch = self._torch
        sorted_ids = sorted(id2name.keys())
        num_classes = len(sorted_ids)
        id_to_idx = {cid: i for i, cid in enumerate(sorted_ids)}

        # Find first step after `"action_id"` and `:` where a digit token is emitted
        matched_step = -1
        decoded_prefix = ""
        for step, tok_id in enumerate(gen_ids[: min(20, len(scores))]):
            tok_str = self.tokenizer.decode([tok_id])
            if "action_id" in decoded_prefix and ":" in decoded_prefix and any(ch.isdigit() for ch in tok_str):
                matched_step = step
                break
            decoded_prefix += tok_str

        if matched_step < 0:
            # Fallback peaking at parsed_action_id
            fallback = np.full(num_classes, -2.0, dtype=np.float32)
            fallback[id_to_idx.get(parsed_action_id, 0)] = 2.0
            return fallback, {"source": "parse_fallback", "matched_step": -1}

        step_log_probs = torch.log_softmax(scores[matched_step][0].float(), dim=-1)
        class_logits = np.full(num_classes, -10.0, dtype=np.float32)

        for idx, cid in enumerate(sorted_ids):
            # Gather single-token encodings for `str(cid)` and `" " + str(cid)`
            cand_lps: list[float] = []
            for s in (str(cid), f" {cid}"):
                toks = self.tokenizer.encode(s, add_special_tokens=False)
                if len(toks) == 1:
                    cand_lps.append(float(step_log_probs[toks[0]].item()))
                elif len(toks) == 2 and matched_step + 1 < len(scores):
                    next_lp = torch.log_softmax(scores[matched_step + 1][0].float(), dim=-1)
                    cand_lps.append(
                        float(step_log_probs[toks[0]].item()) + float(next_lp[toks[1]].item())
                    )
            if cand_lps:
                # Log-sum-exp across leading-space variants
                m = max(cand_lps)
                class_logits[idx] = float(m + np.log(sum(np.exp(v - m) for v in cand_lps)))

        # Guard against numerical underflow; keep parsed action supported
        if not np.all(np.isfinite(class_logits)) or np.max(class_logits) <= -9.5:
            class_logits = np.full(num_classes, -2.0, dtype=np.float32)
            class_logits[id_to_idx.get(parsed_action_id, 0)] = 2.0
            return class_logits, {"source": "degenerate_fallback", "matched_step": matched_step}

        return class_logits, {
            "source": "json_action_id_token",
            "matched_step": matched_step,
            "generated_token": self.tokenizer.decode([gen_ids[matched_step]]),
        }

    def predict_clip(
        self,
        frames: list[Image.Image],
        id2name: dict[int, str],
        causal_history: str | None = None,
    ) -> ClipPrediction:
        torch = self._torch
        system_prompt, user_prompt = build_video_clip_prompts(
            id2name, causal_history=causal_history
        )
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in frames]
        content.append({"type": "text", "text": user_prompt})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt_text],
            images=frames,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prompt_len = int(inputs["input_ids"].shape[1])
        gen_ids = outputs.sequences[0][prompt_len:].tolist()
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        parsed = parse_clip_action_json(raw_text, id2name=id2name)
        default_id = sorted(id2name.keys())[0]
        if parsed.valid and parsed.record is not None:
            rec = parsed.record
        else:
            rec = ClipActionRecord(
                action_id=default_id,
                action_name=id2name[default_id],
                is_transition=False,
                reasoning="Fallback due to invalid JSON output.",
            )

        class_logits, dbg = self._extract_action_logits_from_scores(
            gen_ids=gen_ids,
            scores=outputs.scores,
            id2name=id2name,
            parsed_action_id=rec.action_id,
        )
        class_probs = _softmax_1d(class_logits)
        return ClipPrediction(
            action_id=rec.action_id,
            action_name=rec.action_name,
            is_transition=rec.is_transition,
            reasoning=rec.reasoning,
            class_logits=class_logits,
            class_probs=class_probs,
            schema_valid=parsed.valid,
            strict_json=parsed.strict_json,
            raw_text=raw_text,
            latency_ms=latency_ms,
            logprob_debug=dbg,
        )


class MockVideoVLMEngine:
    """Deterministic multi-frame Video-VLM simulator for offline CPU verification.

    Reads the actual RGB frames (reacting realistically to occlusion, low-light blur, and
    frame-drop perturbations!) and simulates the accuracy/latency gap between zero-shot
    Qwen2.5-VL and occlusion-augmented LoRA Qwen2.5-VL.
    """

    def __init__(
        self,
        mode: str = "zero_shot",
        seed: int = 42,
    ) -> None:
        if mode not in {"zero_shot", "lora"}:
            raise ValueError(f"MockVideoVLMEngine mode must be 'zero_shot' or 'lora', got {mode!r}")
        self.mode = mode
        self.seed = seed
        self.simulated_latency_ms = 1620.0 if mode == "zero_shot" else 1340.0

    def predict_clip(
        self,
        frames: list[Image.Image],
        id2name: dict[int, str],
        causal_history: str | None = None,
    ) -> ClipPrediction:
        sorted_ids = sorted(id2name.keys())
        num_classes = len(sorted_ids)
        accent_protos = np.zeros((num_classes, 3), dtype=np.float32)
        for idx, cid in enumerate(sorted_ids):
            rgb, _ = _ACTION_VISUAL_SPEC.get(cid, ((128, 128, 128), "idle"))
            accent_protos[idx] = np.asarray(rgb, dtype=np.float32) / 255.0

        # Aggregate multi-frame visual cues across the entire 8-frame clip
        frame_affinities: list[np.ndarray] = []
        dark_fracs: list[float] = []
        frame_diffs: list[float] = []
        prev_arr: np.ndarray | None = None

        for im in frames:
            arr = np.asarray(im.resize((40, 30), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            upper = arr[:20, :, :].reshape(-1, 3)
            # Detect dark occluded/dim pixels
            dark_fracs.append(float(np.mean(upper.mean(axis=-1) < 0.22)))
            dists = np.linalg.norm(upper[:, None, :] - accent_protos[None, :, :], axis=-1)
            aff = np.exp(-20.0 * (dists ** 2)).mean(axis=0)
            frame_affinities.append(aff)
            if prev_arr is not None:
                frame_diffs.append(float(np.mean(np.abs(arr - prev_arr))))
            prev_arr = arr

        mean_aff = np.mean(frame_affinities, axis=0)
        mean_dark = float(np.mean(dark_fracs)) if dark_fracs else 0.0
        mean_motion = float(np.mean(frame_diffs)) if frame_diffs else 0.0

        # Deterministic perturbation-sensitive logit scaling
        # LoRA adapts better to domain appearance and occlusion/low-light noise
        sharpness = 26.0 if self.mode == "lora" else 16.0
        noise_scale = (0.30 if self.mode == "lora" else 0.65) * (1.0 + 2.2 * mean_dark)
        if mean_motion < 0.005:
            noise_scale += 0.15  # Slight degradation on frozen/dropped frames

        # Deterministic per-clip pseudo-random noise keyed on pixel checksum
        checksum = int(np.sum(mean_aff * 1e5)) + self.seed + (1000 if self.mode == "lora" else 0)
        rng = np.random.default_rng(abs(checksum) % (2**31 - 1))
        logits = (mean_aff * sharpness + rng.normal(0.0, noise_scale, size=num_classes)).astype(
            np.float32
        )
        # Mild NA damping unless workspace has very low accent activation
        if 0 in id2name:
            na_idx = sorted_ids.index(0)
            if np.max(np.delete(mean_aff, na_idx)) > 0.025:
                logits[na_idx] -= 1.2 if self.mode == "lora" else 0.8

        best_idx = int(np.argmax(logits))
        pred_id = sorted_ids[best_idx]
        pred_name = id2name[pred_id]
        # Detect transition if first half and second half disagree
        half = max(1, len(frame_affinities) // 2)
        first_top = int(np.argmax(np.mean(frame_affinities[:half], axis=0)))
        second_top = int(np.argmax(np.mean(frame_affinities[half:], axis=0)))
        is_transition = first_top != second_top

        rec = ClipActionRecord(
            action_id=pred_id,
            action_name=pred_name,
            is_transition=is_transition,
            reasoning=f"Observed {pred_name} across multi-frame clip (dark={mean_dark:.2f}).",
        )
        raw_text = rec.to_json()
        parsed = parse_clip_action_json(raw_text, id2name=id2name)
        probs = _softmax_1d(logits)
        return ClipPrediction(
            action_id=pred_id,
            action_name=pred_name,
            is_transition=is_transition,
            reasoning=rec.reasoning,
            class_logits=logits,
            class_probs=probs,
            schema_valid=parsed.valid,
            strict_json=parsed.strict_json,
            raw_text=raw_text,
            latency_ms=self.simulated_latency_ms,
            logprob_debug={"source": f"mock_{self.mode}", "mean_dark": round(mean_dark, 3)},
        )
