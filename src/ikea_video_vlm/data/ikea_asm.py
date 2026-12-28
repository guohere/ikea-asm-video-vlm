"""IKEA ASM dataset loader, strict label verifier, split builders, and synthetic fallback.

Design invariant (carried from Semantic_VLM v2 audit):
  - NEVER silently guess or invent integer action IDs when parsing real IKEA ASM data.
    `atomic_action_list.txt` (or verified `action_vocab.json`) MUST exist; otherwise raise
    a clear RuntimeError with exact official download instructions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


OFFICIAL_PRODUCTS = [
    "Kallax_Shelf_Drawer",
    "Lack_Coffee_Table",
    "Lack_Side_Table",
    "Lack_TV_Bench",
]

# Compact 10-class subset of official IKEA ASM atomic actions used for offline CPU synthetic verification.
SYNTHETIC_ACTION_LIST = [
    "NA",
    "pick up leg",
    "spin leg",
    "pick up table top",
    "lay down table top",
    "align leg screw with table thread",
    "attach table leg",
    "flip table",
    "pick up shelf",
    "attach shelf",
]


@dataclass
class VideoSample:
    """Single video timeline sampled at `fps` (default 2.0 Hz)."""

    video_id: str
    product: str
    environment: str
    camera_view: str
    split: str
    fps: float
    frame_labels: list[int]
    frames_dir: str | None = None
    video_path: str | None = None
    source: str = "ikea_asm"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.frame_labels)

    @property
    def duration_sec(self) -> float:
        return self.num_frames / max(self.fps, 1e-6)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VideoSample":
        return cls(
            video_id=str(raw["video_id"]),
            product=str(raw["product"]),
            environment=str(raw["environment"]),
            camera_view=str(raw.get("camera_view", "dev3")),
            split=str(raw["split"]),
            fps=float(raw.get("fps", 2.0)),
            frame_labels=[int(x) for x in raw["frame_labels"]],
            frames_dir=raw.get("frames_dir"),
            video_path=raw.get("video_path"),
            source=str(raw.get("source", "ikea_asm")),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass(frozen=True)
class ClipWindow:
    """Sliding multi-frame window over a sampled video timeline."""

    video_id: str
    window_idx: int
    start_frame: int
    end_frame: int  # half-open
    frame_indices: tuple[int, ...]
    majority_label: int
    is_transition: bool


def save_action_vocab(
    processed_dir: str | Path,
    id2name: dict[int, str],
    source: str,
    na_id: int = 0,
) -> Path:
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = out_dir / "action_vocab.json"
    payload = {
        "source": source,
        "verified": True,
        "na_id": int(na_id),
        "num_classes": len(id2name),
        "id2name": {str(k): str(v) for k, v in sorted(id2name.items())},
    }
    vocab_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return vocab_path


def load_action_vocab(processed_dir: str | Path) -> tuple[dict[int, str], int]:
    vocab_path = Path(processed_dir) / "action_vocab.json"
    if not vocab_path.exists():
        raise RuntimeError(
            f"Missing verified action vocabulary at {vocab_path}. "
            "Run `python scripts/prepare_ikea_asm.py` first."
        )
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not data.get("verified", False) or "id2name" not in data:
        raise RuntimeError(f"Unverified or malformed action_vocab.json at {vocab_path}.")
    id2name = {int(k): str(v) for k, v in data["id2name"].items()}
    na_id = int(data.get("na_id", 0))
    return id2name, na_id


def save_manifest(path: str | Path, samples: list[VideoSample]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(s.to_dict(), ensure_ascii=False) for s in samples]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def load_manifest(path: str | Path) -> list[VideoSample]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    samples: list[VideoSample] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            samples.append(VideoSample.from_dict(json.loads(line)))
    return samples


def load_splits(processed_dir: str | Path) -> dict[str, list[VideoSample]]:
    base = Path(processed_dir)
    return {
        split: load_manifest(base / f"{split}.jsonl")
        for split in ("train", "val", "test")
    }


def extract_clip_windows(
    sample: VideoSample,
    clip_seconds: float = 4.0,
    stride_seconds: float = 2.0,
    num_frames_per_clip: int = 8,
) -> list[ClipWindow]:
    """Slice a VideoSample into overlapping fixed-duration clip windows."""
    t_len = sample.num_frames
    if t_len == 0:
        return []
    win_len = max(1, int(round(clip_seconds * sample.fps)))
    stride = max(1, int(round(stride_seconds * sample.fps)))

    starts = list(range(0, max(1, t_len - win_len + 1), stride))
    if starts[-1] + win_len < t_len:
        starts.append(max(0, t_len - win_len))

    windows: list[ClipWindow] = []
    for w_idx, start in enumerate(starts):
        end = min(t_len, start + win_len)
        sub_labels = sample.frame_labels[start:end]
        counts: dict[int, int] = {}
        for lbl in sub_labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        majority_label = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        is_transition = len(set(sub_labels)) > 1
        # Uniformly sample `num_frames_per_clip` indices within [start, end - 1]
        if end - start == 1:
            indices = tuple(start for _ in range(num_frames_per_clip))
        else:
            lin = np.linspace(start, end - 1, num_frames_per_clip)
            indices = tuple(int(round(x)) for x in lin)
        windows.append(
            ClipWindow(
                video_id=sample.video_id,
                window_idx=w_idx,
                start_frame=start,
                end_frame=end,
                frame_indices=indices,
                majority_label=int(majority_label),
                is_transition=is_transition,
            )
        )
    return windows


def load_video_frames(
    sample: VideoSample,
    indices: list[int] | tuple[int, ...] | None = None,
    root_dir: str | Path | None = None,
) -> list[Image.Image]:
    """Load PIL RGB frames for a VideoSample (either all timeline frames or selected indices)."""
    target_indices = (
        list(range(sample.num_frames)) if indices is None else [int(i) for i in indices]
    )
    if not target_indices:
        return []

    def _resolve(rel_or_abs: str | None) -> Path | None:
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs)
        if p.exists():
            return p
        if root_dir is not None:
            cand = Path(root_dir) / p
            if cand.exists():
                return cand
        return p

    frames_dir = _resolve(sample.frames_dir)
    if frames_dir is not None and frames_dir.exists():
        img_files = sorted(
            [
                f
                for f in frames_dir.iterdir()
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            ]
        )
        if not img_files:
            raise RuntimeError(f"No image frames found in {frames_dir} for {sample.video_id}")
        n_files = len(img_files)
        loaded: list[Image.Image] = []
        for idx in target_indices:
            clamped = min(max(idx, 0), n_files - 1)
            with Image.open(img_files[clamped]) as im:
                loaded.append(im.convert("RGB"))
        return loaded

    video_path = _resolve(sample.video_path)
    if video_path is not None and video_path.exists():
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "opencv-python is required to decode .mp4 videos directly. "
                "Install `opencv-python-headless` or pre-extract frames into `frames_dir`."
            ) from exc

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_native = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ratio = native_fps / max(sample.fps, 1e-6)
        loaded = []
        for idx in target_indices:
            native_idx = int(round(idx * ratio))
            if total_native > 0:
                native_idx = min(max(native_idx, 0), total_native - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, native_idx)
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Failed reading native frame {native_idx} from {video_path}"
                )
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            loaded.append(Image.fromarray(frame_rgb))
        cap.release()
        return loaded

    raise FileNotFoundError(
        f"Neither frames_dir ({sample.frames_dir}) nor video_path ({sample.video_path}) "
        f"exists for video_id={sample.video_id}"
    )


def _find_first_existing(base: Path, candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = base / rel
        if p.exists():
            return p
    return None


def parse_atomic_action_list(action_list_path: Path) -> tuple[dict[int, str], int]:
    """Parse official IKEA ASM `atomic_action_list.txt` strictly (0 = NA, 1..32 = actions)."""
    lines = [
        ln.strip()
        for ln in action_list_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not lines:
        raise RuntimeError(f"Empty atomic_action_list.txt at {action_list_path}")

    id2name: dict[int, str] = {}
    if lines[0].lower() in {"na", "n/a", "background"}:
        for i, name in enumerate(lines):
            id2name[i] = name
        na_id = 0
    else:
        # Official IKEA ASM `atomic_action_list.txt` lists 32 foreground actions (1..32)
        # while 0 is reserved for NA / background.
        id2name[0] = "NA"
        for i, name in enumerate(lines, start=1):
            id2name[i] = name
        na_id = 0
    return id2name, na_id


def _infer_product_and_env(scan_name: str) -> tuple[str, str]:
    parts = scan_name.replace("\\", "/").strip("/").split("/")
    product = "Unknown_Product"
    for p in OFFICIAL_PRODUCTS:
        if any(p.lower() in seg.lower() for seg in parts):
            product = p
            break
    # Scan folder names look like `0001_black_table_01_01_2019_08_12_14_19`
    scan_leaf = parts[-1]
    tokens = scan_leaf.split("_")
    env = f"env_{tokens[0]}" if tokens else "env_unknown"
    return product, env


def _resample_labels(native_labels: list[int], native_fps: float, target_fps: float) -> list[int]:
    if not native_labels:
        return []
    duration_sec = len(native_labels) / max(native_fps, 1e-6)
    target_n = max(1, int(round(duration_sec * target_fps)))
    step = native_fps / max(target_fps, 1e-6)
    out: list[int] = []
    n_native = len(native_labels)
    for t in range(target_n):
        idx = min(n_native - 1, int(round(t * step)))
        out.append(int(native_labels[idx]))
    return out


def prepare_official_ikea_asm(
    raw_dir: str | Path,
    processed_dir: str | Path,
    camera_view: str = "dev3",
    sample_fps: float = 2.0,
    seed: int = 42,
    val_ratio: float = 0.2,
    max_videos: int | None = None,
) -> tuple[dict[str, list[VideoSample]], dict[int, str], int]:
    """Prepare official IKEA ASM cross-environment train/val/test splits strictly from disk.

    Raises RuntimeError with actionable instructions if official metadata/annotations are missing.
    """
    raw = Path(raw_dir)
    action_list_path = _find_first_existing(
        raw,
        [
            "ANU_ikea_dataset/indexing_files/atomic_action_list.txt",
            "annotations/atomic_action_list.txt",
            "atomic_action_list.txt",
            "indexing_files/atomic_action_list.txt",
            "action_annotations/atomic_action_list.txt",
        ],
    )
    if action_list_path is None:
        raise RuntimeError(
            f"Official IKEA ASM `atomic_action_list.txt` not found under {raw}. "
            "Refusing to guess class IDs. Clone `https://github.com/IkeaASM/IKEA_ASM_Dataset` "
            "and place `annotations/` + `indexing_files/` + RGB view (`dev3`) into "
            f"`{raw}`, or run with `--source synthetic` for offline CPU verification."
        )

    id2name, na_id = parse_atomic_action_list(action_list_path)
    name2id = {v.strip().lower(): k for k, v in id2name.items()}

    gt_json_path = _find_first_existing(
        raw,
        [
            "annotations/gt_segments.json",
            "gt_segments.json",
            "action_annotations/gt_segments.json",
        ],
    )
    if gt_json_path is None:
        raise RuntimeError(
            f"Official IKEA ASM `gt_segments.json` not found under {raw}. "
            "Place the official IKEA ASM annotations JSON under `data/ikea_asm_raw/annotations/`."
        )

    gt_raw = json.loads(gt_json_path.read_text(encoding="utf-8"))
    database: dict[str, Any] = gt_raw.get("database", gt_raw)

    train_split_path = _find_first_existing(
        raw,
        [
            "ANU_ikea_dataset/indexing_files/train_cross_env.txt",
            "indexing_files/train_cross_env.txt",
            "train_cross_env.txt",
            "annotations/train_cross_env.txt",
        ],
    )
    test_split_path = _find_first_existing(
        raw,
        [
            "ANU_ikea_dataset/indexing_files/test_cross_env.txt",
            "indexing_files/test_cross_env.txt",
            "test_cross_env.txt",
            "annotations/test_cross_env.txt",
        ],
    )
    train_scans = (
        {
            ln.strip().replace("\\", "/")
            for ln in train_split_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        if train_split_path
        else set()
    )
    test_scans = (
        {
            ln.strip().replace("\\", "/")
            for ln in test_split_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        if test_split_path
        else set()
    )

    all_samples: list[VideoSample] = []
    for scan_key, entry in sorted(database.items()):
        scan_norm = scan_key.replace("\\", "/").strip("/")
        ann_list = entry.get("annotation", [])
        native_fps = float(entry.get("fps", 30.0))

        # Determine video / frames location on disk
        cand_video = _find_first_existing(
            raw,
            [
                f"ANU_ikea_dataset/{scan_norm}/{camera_view}/scan_video.avi",
                f"ANU_ikea_dataset/{scan_norm}/{camera_view}/scan_video.mp4",
                f"{scan_norm}/{camera_view}/scan_video.avi",
                f"{scan_norm}/{camera_view}/scan_video.mp4",
                f"ANU_ikea_dataset_video/{scan_norm}/{camera_view}/scan_video.avi",
                f"ANU_ikea_dataset_video/{scan_norm}/{camera_view}/scan_video.mp4",
                f"videos/{scan_norm}/{camera_view}.mp4",
            ],
        )
        cand_frames = _find_first_existing(
            raw,
            [
                f"ANU_ikea_dataset/{scan_norm}/{camera_view}/images",
                f"{scan_norm}/{camera_view}/images",
                f"ANU_ikea_dataset_video/{scan_norm}/{camera_view}/images",
                f"frames/{scan_norm}/{camera_view}",
            ],
        )
        if cand_video is None and cand_frames is None:
            continue

        # Reconstruct native per-frame labels strictly from annotation segments
        max_end_frame = 0
        parsed_segs: list[tuple[int, int, int]] = []
        for seg in ann_list:
            seg_bounds = seg.get("segment", [0, 0])
            s_val, e_val = float(seg_bounds[0]), float(seg_bounds[1])
            # Official gt_segments.json stores frame indices or seconds; handle both safely
            if entry.get("subset") is not None and e_val > 1000:
                s_f, e_f = int(round(s_val)), int(round(e_val))
            elif max(s_val, e_val) > 600:
                s_f, e_f = int(round(s_val)), int(round(e_val))
            else:
                s_f = int(round(s_val * native_fps))
                e_f = int(round(e_val * native_fps))
            lbl_str = str(seg.get("label", "")).strip().lower()
            if "label_id" in seg and int(seg["label_id"]) in id2name:
                lbl_id = int(seg["label_id"])
            elif lbl_str in name2id:
                lbl_id = name2id[lbl_str]
            else:
                raise RuntimeError(
                    f"Unrecognized action label {seg!r} in scan {scan_key}; "
                    f"not found in verified atomic_action_list.txt."
                )
            max_end_frame = max(max_end_frame, e_f)
            parsed_segs.append((s_f, e_f, lbl_id))

        if max_end_frame <= 0:
            continue

        native_labels = [na_id] * max_end_frame
        for s_f, e_f, lbl_id in parsed_segs:
            for idx in range(max(0, s_f), min(max_end_frame, e_f)):
                native_labels[idx] = lbl_id

        sampled_labels = _resample_labels(native_labels, native_fps, sample_fps)
        product, env = _infer_product_and_env(scan_norm)
        if scan_norm in test_scans or entry.get("subset") == "testing":
            split = "test"
        elif scan_norm in train_scans or entry.get("subset") == "training":
            split = "train"
        else:
            split = "train"

        all_samples.append(
            VideoSample(
                video_id=scan_norm.replace("/", "__"),
                product=product,
                environment=env,
                camera_view=camera_view,
                split=split,
                fps=sample_fps,
                frame_labels=sampled_labels,
                frames_dir=str(cand_frames) if cand_frames else None,
                video_path=str(cand_video) if cand_video else None,
                source="ikea_asm",
                metadata={"scan_name": scan_norm, "native_fps": native_fps},
            )
        )

    if not all_samples:
        raise RuntimeError(
            f"Found `gt_segments.json` under {raw}, but matched 0 RGB videos/frames "
            f"for camera_view='{camera_view}'. Check that your downloaded videos match the scan paths."
        )

    if max_videos is not None and len(all_samples) > max_videos:
        rng = random.Random(seed)
        rng.shuffle(all_samples)
        all_samples = all_samples[:max_videos]

    # Carve out a leak-free validation split from training videos grouped by environment
    train_pool = [s for s in all_samples if s.split == "train"]
    test_list = [s for s in all_samples if s.split == "test"]
    rng = random.Random(seed)
    envs = sorted({s.environment for s in train_pool})
    rng.shuffle(envs)
    val_env_count = max(1, int(round(len(envs) * val_ratio))) if len(envs) > 1 else 0
    val_envs = set(envs[:val_env_count])

    train_list: list[VideoSample] = []
    val_list: list[VideoSample] = []
    for s in train_pool:
        if val_envs and s.environment in val_envs:
            s.split = "val"
            val_list.append(s)
        else:
            train_list.append(s)
    if not val_list and len(train_list) >= 4:
        n_val = max(1, int(round(len(train_list) * val_ratio)))
        val_list = train_list[:n_val]
        for s in val_list:
            s.split = "val"
        train_list = train_list[n_val:]

    splits = {"train": train_list, "val": val_list, "test": test_list}
    save_action_vocab(processed_dir, id2name=id2name, source="ikea_asm", na_id=na_id)
    for split_name, items in splits.items():
        save_manifest(Path(processed_dir) / f"{split_name}.jsonl", items)
    return splits, id2name, na_id


# Color palette & motion signatures for synthetic assembly frames
_ACTION_VISUAL_SPEC: dict[int, tuple[tuple[int, int, int], str]] = {
    0: ((165, 165, 170), "idle"),          # NA
    1: ((220, 120, 50), "pick_leg"),       # pick up leg
    2: ((235, 170, 40), "spin_leg"),       # spin leg
    3: ((70, 130, 210), "pick_top"),       # pick up table top
    4: ((55, 100, 185), "lay_top"),        # lay down table top
    5: ((190, 70, 180), "align_screw"),    # align leg screw with table thread
    6: ((60, 185, 110), "attach_leg"),     # attach table leg
    7: ((215, 75, 85), "flip_table"),      # flip table
    8: ((65, 190, 200), "pick_shelf"),     # pick up shelf
    9: ((130, 195, 70), "attach_shelf"),   # attach shelf
}

_ENV_BG_COLOR: dict[str, tuple[int, int, int]] = {
    "env_0": (225, 222, 215),
    "env_1": (205, 212, 222),
    "env_2": (218, 210, 198),
    "env_3": (195, 205, 200),
    "env_4": (212, 200, 208),
}

_PRODUCT_WOOD_TINT: dict[str, tuple[int, int, int]] = {
    "Kallax_Shelf_Drawer": (178, 140, 96),
    "Lack_Coffee_Table": (88, 74, 66),
    "Lack_Side_Table": (235, 232, 225),
    "Lack_TV_Bench": (132, 94, 64),
}


def _render_synthetic_assembly_frame(
    action_id: int,
    step_phase: float,
    product: str,
    environment: str,
    rng: random.Random,
    size: tuple[int, int] = (160, 120),
) -> Image.Image:
    """Render a clean, visually distinct synthetic assembly frame for offline CPU verification."""
    w, h = size
    bg = _ENV_BG_COLOR.get(environment, (215, 215, 215))
    # Subtle lighting jitter per frame
    jitter = rng.randint(-6, 6)
    bg_rgb = tuple(min(255, max(0, c + jitter)) for c in bg)
    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)

    # Workbench floor surface
    wood = _PRODUCT_WOOD_TINT.get(product, (150, 120, 90))
    draw.rectangle([0, int(h * 0.65), w, h], fill=(120, 112, 102))
    # Furniture workpiece on workbench
    draw.rectangle([28, 56, 132, 86], fill=wood, outline=(45, 40, 35), width=2)

    accent, mode = _ACTION_VISUAL_SPEC.get(action_id, ((160, 160, 160), "idle"))
    angle = step_phase * 2.0 * math.pi
    cx = int(w * 0.5 + 16 * math.cos(angle))
    cy = int(h * 0.45 + 10 * math.sin(angle))

    if mode == "idle":
        draw.rectangle([12, 14, 34, 34], fill=accent)
    elif mode == "pick_leg":
        y_off = int(20 * (1.0 - step_phase))
        draw.rectangle([22, 24 + y_off, 36, 70 + y_off], fill=accent, outline=(30, 30, 30))
        draw.ellipse([18, 22 + y_off, 34, 38 + y_off], fill=(235, 195, 160))
    elif mode == "spin_leg":
        dx = int(14 * math.cos(angle * 2))
        draw.line([80 - dx, 30, 80 + dx, 76], fill=accent, width=6)
        draw.ellipse([72, 46, 88, 62], fill=(235, 195, 160))
    elif mode == "pick_top":
        y_off = int(18 * (1.0 - step_phase))
        draw.rectangle([34, 16 + y_off, 126, 40 + y_off], fill=accent, outline=(30, 30, 30))
    elif mode == "lay_top":
        y_off = int(22 * step_phase)
        draw.rectangle([30, 28 + y_off, 130, 52 + y_off], fill=accent, outline=(25, 25, 25))
    elif mode == "align_screw":
        draw.polygon([(70, 24), (90, 24), (80, 62)], fill=accent, outline=(20, 20, 20))
        draw.ellipse([74, 58, 86, 70], fill=(245, 230, 70))
    elif mode == "attach_leg":
        draw.rectangle([108, 28, 122, 82], fill=accent, outline=(25, 25, 25))
        draw.rectangle([98, 52, 132, 64], fill=(235, 195, 160))
    elif mode == "flip_table":
        dx = int(28 * math.sin(angle))
        draw.polygon(
            [(40 + dx, 32), (120 - dx, 32), (126, 78), (34, 78)],
            fill=accent,
            outline=(30, 30, 30),
        )
    elif mode == "pick_shelf":
        draw.rectangle([16, 18, 92, 34], fill=accent, outline=(25, 25, 25))
        draw.ellipse([48, 14, 62, 28], fill=(235, 195, 160))
    elif mode == "attach_shelf":
        draw.rectangle([36, 42, 124, 56], fill=accent, outline=(25, 25, 25))
        draw.rectangle([36, 68, 124, 80], fill=accent, outline=(25, 25, 25))

    # Small worker hand cue moving gently
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(235, 195, 160), outline=(90, 65, 50))
    return img


def build_synthetic_ikea_dataset(
    processed_dir: str | Path,
    sample_fps: float = 2.0,
    seed: int = 42,
    videos_per_split: tuple[int, int, int] = (16, 6, 10),
    render_frames: bool = True,
) -> tuple[dict[str, list[VideoSample]], dict[int, str], int]:
    """Generate a deterministic multi-environment, multi-product synthetic IKEA ASM benchmark.

    Environments are strictly separated across splits (cross-environment protocol):
      - train: env_0, env_1, env_2
      - val  : env_3
      - test : env_4
    """
    rng = random.Random(seed)
    base_dir = Path(processed_dir)
    frames_root = base_dir / "synthetic_frames"
    id2name = {i: name for i, name in enumerate(SYNTHETIC_ACTION_LIST)}
    na_id = 0

    # Product-specific canonical assembly grammars (realistic ordering + variations)
    product_grammars: dict[str, list[int]] = {
        "Kallax_Shelf_Drawer": [0, 3, 4, 8, 9, 5, 9, 7, 0],
        "Lack_Coffee_Table": [0, 3, 4, 1, 5, 2, 6, 1, 2, 6, 7, 0],
        "Lack_Side_Table": [0, 4, 1, 2, 6, 1, 5, 2, 6, 7, 0],
        "Lack_TV_Bench": [0, 3, 4, 8, 9, 1, 5, 2, 6, 7, 0],
    }
    split_envs = {
        "train": ["env_0", "env_1", "env_2"],
        "val": ["env_3"],
        "test": ["env_4"],
    }
    split_counts = {
        "train": videos_per_split[0],
        "val": videos_per_split[1],
        "test": videos_per_split[2],
    }

    splits: dict[str, list[VideoSample]] = {"train": [], "val": [], "test": []}
    for split_name, n_vids in split_counts.items():
        for i in range(n_vids):
            product = OFFICIAL_PRODUCTS[i % len(OFFICIAL_PRODUCTS)]
            env = split_envs[split_name][i % len(split_envs[split_name])]
            vid_id = f"syn_{split_name}_{i:03d}_{product.lower()}"
            grammar = list(product_grammars[product])
            # Randomly drop or repeat one non-NA step for realistic structural variance
            if rng.random() < 0.35 and len(grammar) > 6:
                pos = rng.randint(1, len(grammar) - 2)
                grammar.insert(pos, grammar[pos])

            frame_labels: list[int] = []
            seg_phases: list[float] = []
            for act_id in grammar:
                dur_frames = rng.randint(4, 7) if act_id == 0 else rng.randint(6, 11)
                for k in range(dur_frames):
                    frame_labels.append(act_id)
                    seg_phases.append(k / max(1, dur_frames - 1))

            vid_frames_dir: str | None = None
            if render_frames:
                fdir = frames_root / vid_id
                fdir.mkdir(parents=True, exist_ok=True)
                for t, (act_id, phase) in enumerate(zip(frame_labels, seg_phases)):
                    im = _render_synthetic_assembly_frame(
                        action_id=act_id,
                        step_phase=phase,
                        product=product,
                        environment=env,
                        rng=rng,
                    )
                    im.save(fdir / f"frame_{t:05d}.jpg", quality=90)
                vid_frames_dir = str(fdir)

            splits[split_name].append(
                VideoSample(
                    video_id=vid_id,
                    product=product,
                    environment=env,
                    camera_view="dev3",
                    split=split_name,
                    fps=sample_fps,
                    frame_labels=frame_labels,
                    frames_dir=vid_frames_dir,
                    video_path=None,
                    source="synthetic",
                    metadata={"grammar_len": len(grammar)},
                )
            )

    save_action_vocab(base_dir, id2name=id2name, source="synthetic", na_id=na_id)
    for split_name, items in splits.items():
        save_manifest(base_dir / f"{split_name}.jsonl", items)
    return splits, id2name, na_id


def build_unseen_product_few_shot_splits(
    all_samples: list[VideoSample],
    unseen_product: str = "Lack_TV_Bench",
    k_shots_grid: list[int] | tuple[int, ...] = (0, 5, 10, 25),
    seed: int = 42,
) -> dict[str, Any]:
    """Construct leak-free unseen-product generalization & few-shot adaptation splits.

    - `base_train`: all videos from products != `unseen_product` (train+val).
    - `unseen_support_pool`: first 40% of `unseen_product` videos (strictly separate videos).
    - `unseen_test`: remaining 60% of `unseen_product` videos.
    - For each K in `k_shots_grid`, selects K labeled clips/windows from `unseen_support_pool`
      (or videos scaled cleanly) so we measure genuine zero-shot -> few-shot adaptation!
    """
    rng = random.Random(seed)
    base_train = [s for s in all_samples if s.product != unseen_product]
    unseen = [s for s in all_samples if s.product == unseen_product]
    rng.shuffle(unseen)

    if len(unseen) < 2:
        raise ValueError(
            f"Need at least 2 videos of unseen_product='{unseen_product}' to split support/test; "
            f"found {len(unseen)}."
        )

    n_support = max(1, int(round(len(unseen) * 0.4)))
    if n_support >= len(unseen):
        n_support = len(unseen) - 1
    support_videos = unseen[:n_support]
    test_videos = unseen[n_support:]

    # Build clip pool from support videos for exact K-clip supervision
    support_clips: list[tuple[str, ClipWindow]] = []
    for vid in support_videos:
        for w in extract_clip_windows(vid):
            support_clips.append((vid.video_id, w))
    rng.shuffle(support_clips)

    k_sets: dict[int, list[dict[str, Any]]] = {}
    for k in k_shots_grid:
        chosen = support_clips[: min(k, len(support_clips))]
        k_sets[int(k)] = [
            {
                "video_id": vid_id,
                "start_frame": w.start_frame,
                "end_frame": w.end_frame,
                "majority_label": w.majority_label,
            }
            for vid_id, w in chosen
        ]

    return {
        "unseen_product": unseen_product,
        "base_train_videos": base_train,
        "support_videos": support_videos,
        "unseen_test_videos": test_videos,
        "few_shot_clips": k_sets,
    }
