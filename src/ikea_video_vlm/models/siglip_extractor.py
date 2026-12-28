"""SigLIP 2 frame feature extractor (HF GPU + deterministic CPU mock) with .npz caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np
from PIL import Image

from ikea_video_vlm.data.ikea_asm import VideoSample, _ACTION_VISUAL_SPEC, load_video_frames
from ikea_video_vlm.data.video_perturbations import apply_video_perturbation


@dataclass
class FrameFeatureOutput:
    embeddings: np.ndarray        # [T, D] float32, L2-normalized
    zero_shot_logits: np.ndarray  # [T, C] float32
    latency_ms_per_frame: float


class BaseFrameExtractor(Protocol):
    embed_dim: int

    def extract_frames(
        self, frames: list[Image.Image], id2name: dict[int, str]
    ) -> FrameFeatureOutput: ...


def _action_text_prompt(action_name: str) -> str:
    if action_name.strip().lower() in {"na", "n/a", "background"}:
        return "a person pausing or idle at a tabletop assembly workstation with no active assembly motion"
    return f"overhead tabletop camera view of hands assembling a mechanical toy vehicle: {action_name}"


def _center_crop_pil(im: Image.Image, frac: float = 0.75) -> Image.Image:
    if frac >= 0.999:
        return im
    w, h = im.size
    nw = max(32, int(round(w * frac)))
    nh = max(32, int(round(h * frac)))
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    return im.crop((x0, y0, x0 + nw, y0 + nh))


class HFSigLIPFrameExtractor:
    """Real HuggingFace SigLIP 2 frame encoder with optional DINOv2 workspace-crop dual encoder."""

    def __init__(
        self,
        model_id: str = "google/siglip2-base-patch16-224",
        device: str | None = None,
        batch_size: int = 32,
        dinov2_model_id: str | None = None,
        workspace_crop_frac: float = 0.75,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        self._torch = torch
        self.model_id = model_id
        self.dinov2_model_id = dinov2_model_id
        self.workspace_crop_frac = float(workspace_crop_frac)
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.eval()
        self.embed_dim = int(self.model.config.vision_config.hidden_size)

        self.dino_processor = None
        self.dino_model = None
        if dinov2_model_id:
            self.dino_processor = AutoImageProcessor.from_pretrained(dinov2_model_id)
            self.dino_model = AutoModel.from_pretrained(dinov2_model_id, dtype=dtype).to(self.device)
            self.dino_model.eval()
            self.embed_dim += int(self.dino_model.config.hidden_size)

        self._text_cache_key: tuple[tuple[int, str], ...] | None = None
        self._text_embeds: Any = None

    def _get_text_embeds(self, id2name: dict[int, str]) -> Any:
        torch = self._torch
        key = tuple(sorted(id2name.items()))
        if self._text_cache_key == key and self._text_embeds is not None:
            return self._text_embeds
        prompts = [_action_text_prompt(name) for _, name in key]
        inputs = self.processor(
            text=prompts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            text_feats = self.model.get_text_features(**inputs)
            if hasattr(text_feats, "pooler_output"):
                text_feats = text_feats.pooler_output
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self._text_cache_key = key
        self._text_embeds = text_feats
        return text_feats

    def extract_frames(
        self, frames: list[Image.Image], id2name: dict[int, str]
    ) -> FrameFeatureOutput:
        torch = self._torch
        if not frames:
            c = len(id2name)
            return FrameFeatureOutput(
                embeddings=np.zeros((0, self.embed_dim), dtype=np.float32),
                zero_shot_logits=np.zeros((0, c), dtype=np.float32),
                latency_ms_per_frame=0.0,
            )

        text_embeds = self._get_text_embeds(id2name)
        logit_scale = (
            self.model.logit_scale.exp().float()
            if hasattr(self.model, "logit_scale")
            else torch.tensor(10.0, device=self.device)
        )
        logit_bias = (
            self.model.logit_bias.float()
            if hasattr(self.model, "logit_bias")
            else torch.tensor(0.0, device=self.device)
        )

        embs_list: list[np.ndarray] = []
        logits_list: list[np.ndarray] = []

        t0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(frames), self.batch_size):
                batch = frames[start : start + self.batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                img_feats = self.model.get_image_features(**inputs)
                if hasattr(img_feats, "pooler_output"):
                    img_feats = img_feats.pooler_output
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                logits = (img_feats.float() @ text_embeds.float().T) * logit_scale + logit_bias

                if self.dino_model is not None and self.dino_processor is not None:
                    crops = [_center_crop_pil(im, self.workspace_crop_frac) for im in batch]
                    d_in = self.dino_processor(images=crops, return_tensors="pt").to(self.device)
                    d_out = self.dino_model(**d_in)
                    d_feats = d_out.last_hidden_state[:, 0, :]  # CLS token
                    d_feats = d_feats / d_feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    combined = torch.cat([img_feats.float(), d_feats.float()], dim=-1)
                    combined = combined / combined.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    embs_list.append(combined.cpu().numpy())
                else:
                    embs_list.append(img_feats.float().cpu().numpy())
                logits_list.append(logits.cpu().numpy())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        embeddings = np.concatenate(embs_list, axis=0).astype(np.float32)
        zero_shot_logits = np.concatenate(logits_list, axis=0).astype(np.float32)
        return FrameFeatureOutput(
            embeddings=embeddings,
            zero_shot_logits=zero_shot_logits,
            latency_ms_per_frame=elapsed_ms / max(1, len(frames)),
        )


class MockSigLIPFrameExtractor:
    """Deterministic visual feature extractor for fast offline CPU verification.

    Computes real RGB spatial grid + color-histogram + temporal motion features directly
    from the PIL frames (so perturbations like occlusion, low-light blur, and frame drop
    genuinely perturb embeddings and zero-shot logits!).
    """

    def __init__(self, embed_dim: int = 128, simulated_ms_per_frame: float = 8.5) -> None:
        self.embed_dim = embed_dim
        self.simulated_ms_per_frame = simulated_ms_per_frame

    def extract_frames(
        self, frames: list[Image.Image], id2name: dict[int, str]
    ) -> FrameFeatureOutput:
        num_classes = len(id2name)
        if not frames:
            return FrameFeatureOutput(
                embeddings=np.zeros((0, self.embed_dim), dtype=np.float32),
                zero_shot_logits=np.zeros((0, num_classes), dtype=np.float32),
                latency_ms_per_frame=self.simulated_ms_per_frame,
            )

        sorted_ids = sorted(id2name.keys())
        # Precompute action accent color prototypes (normalized RGB) for zero-shot visual similarity
        accent_protos = np.zeros((len(sorted_ids), 3), dtype=np.float32)
        for idx, cid in enumerate(sorted_ids):
            rgb, _ = _ACTION_VISUAL_SPEC.get(cid, ((128, 128, 128), "idle"))
            accent_protos[idx] = np.asarray(rgb, dtype=np.float32) / 255.0

        raw_embs: list[np.ndarray] = []
        raw_logits: list[np.ndarray] = []
        prev_small: np.ndarray | None = None

        for frame in frames:
            small = np.asarray(frame.resize((32, 24), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            # 1) 4x4 spatial RGB grid mean -> 48 dims
            grid = small.reshape(4, 6, 4, 8, 3).mean(axis=(1, 3)).reshape(-1)
            # 2) Upper workspace region color histogram (8 bins x 3 channels) -> 24 dims
            upper = small[:16, :, :]
            hists = []
            for ch in range(3):
                h, _ = np.histogram(upper[:, :, ch], bins=8, range=(0.0, 1.0), density=False)
                hists.append(h.astype(np.float32) / max(1.0, float(upper.shape[0] * upper.shape[1])))
            hist_vec = np.concatenate(hists, axis=0)
            # 3) Temporal frame-difference motion grid (4x4) -> 16 dims
            if prev_small is None:
                motion = np.zeros(16, dtype=np.float32)
            else:
                diff = np.abs(small - prev_small).mean(axis=-1)
                motion = diff.reshape(4, 6, 4, 8).mean(axis=(1, 3)).reshape(-1)
            prev_small = small

            # 4) Global stats + center-vs-border contrast -> 12 dims
            center = small[6:18, 8:24, :]
            stats = np.concatenate(
                [
                    small.mean(axis=(0, 1)),
                    small.std(axis=(0, 1)),
                    center.mean(axis=(0, 1)),
                    center.std(axis=(0, 1)),
                ]
            )
            # 5) Accent proximity scores in upper/mid workspace -> num_classes dims
            # Match foreground pixels that deviate from background grey/wood
            pixels = upper.reshape(-1, 3)
            # Distance from each pixel to each class accent RGB
            dists = np.linalg.norm(pixels[:, None, :] - accent_protos[None, :, :], axis=-1)
            # Fraction of pixels close to each prototype (soft RBF affinity)
            affinity = np.exp(-16.0 * (dists ** 2)).mean(axis=0)  # [C]
            # Realistic zero-shot logits (noisy single-frame cue without temporal context)
            zs_logits = (affinity * 14.0 - 1.5).astype(np.float32)
            # Slight background prior penalty so single-frame SigLIP has realistic ambiguity
            if 0 in id2name:
                na_pos = sorted_ids.index(0)
                zs_logits[na_pos] *= 0.85

            feat = np.concatenate([grid, hist_vec, motion, stats, affinity.astype(np.float32)])
            if len(feat) < self.embed_dim:
                feat = np.pad(feat, (0, self.embed_dim - len(feat)))
            else:
                feat = feat[: self.embed_dim]
            norm = float(np.linalg.norm(feat))
            if norm > 1e-6:
                feat = feat / norm
            raw_embs.append(feat.astype(np.float32))
            raw_logits.append(zs_logits)

        return FrameFeatureOutput(
            embeddings=np.stack(raw_embs, axis=0),
            zero_shot_logits=np.stack(raw_logits, axis=0),
            latency_ms_per_frame=self.simulated_ms_per_frame,
        )


def extract_or_load_video_features(
    sample: VideoSample,
    extractor: BaseFrameExtractor,
    id2name: dict[int, str],
    cache_dir: str | Path | None = None,
    pert_name: str = "clean",
    pert_type: str = "clean",
    pert_params: dict[str, Any] | None = None,
    seed: int = 42,
    force_recompute: bool = False,
) -> FrameFeatureOutput:
    """Extract (or load cached .npz) frame features for a VideoSample under a perturbation."""
    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir) / pert_name
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"{sample.video_id}.npz"
        if cache_path.exists() and not force_recompute:
            arr = np.load(cache_path)
            return FrameFeatureOutput(
                embeddings=arr["embeddings"].astype(np.float32),
                zero_shot_logits=arr["zero_shot_logits"].astype(np.float32),
                latency_ms_per_frame=float(arr["latency_ms_per_frame"]),
            )

    frames = load_video_frames(sample)
    if pert_type != "clean":
        frames = apply_video_perturbation(frames, pert_type=pert_type, params=pert_params, seed=seed)
    out = extractor.extract_frames(frames, id2name=id2name)
    if cache_path is not None:
        np.savez_compressed(
            cache_path,
            embeddings=out.embeddings,
            zero_shot_logits=out.zero_shot_logits,
            latency_ms_per_frame=np.asarray(out.latency_ms_per_frame, dtype=np.float32),
        )
    return out
