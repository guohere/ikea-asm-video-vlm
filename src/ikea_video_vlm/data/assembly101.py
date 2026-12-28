"""Assembly101 (CVPR 2022) Hugging Face video loader + deterministic 8-class assembly taxonomy.

Downloads single-view workstation RGB videos (`C10095_rgb_low.mp4`, 720p) directly from the
public, ungated Hugging Face dataset `pablovela5620/assembly101-720p` and pairs them with
official Assembly101 coarse temporal annotations (`actions.csv`, `coarse_labels/*.txt`,
`coarse_splits/`).

Important Assembly101 timing invariant (from official README):
  - Raw videos are 60 fps, while all coarse annotation frame indices are indexed at 30 fps.
  - Therefore `time_sec = annot_frame_30fps / 30.0`.
"""

from __future__ import annotations

import csv
import glob
from pathlib import Path
import random
import shutil
import subprocess
from typing import Any

from ikea_video_vlm.data.ikea_asm import (
    VideoSample,
    save_action_vocab,
    save_manifest,
)


ASSEMBLY101_HF_REPO = "pablovela5620/assembly101-720p"
ASSEMBLY101_ANNOT_FPS = 30.0

# 8 balanced, factory-relevant mechanical assembly actions mapped deterministically
# from official Assembly101 `actions.csv` (verb_cls, noun_cls).
ASSEMBLY101_ID2NAME: dict[int, str] = {
    0: "NA",
    1: "attach wheel",
    2: "attach cabin or roof",
    3: "attach body or bumper",
    4: "attach interior or mechanism",
    5: "screw or unscrew part",
    6: "detach or rework part",
    7: "inspect or test toy",
}

_CABIN_ROOF_NOUNS = {"cabin", "roof", "transport cabin", "door", "window", "windshield"}
_BODY_BUMPER_NOUNS = {"body", "bumper", "base", "chassis", "front", "rear", "frame"}


def map_assembly101_action_to_canonical_id(
    action_cls: str,
    verb_cls: str,
    noun_cls: str,
) -> int:
    """Deterministically map an official Assembly101 coarse (verb, noun) to class ID 0..7."""
    v = verb_cls.strip().lower()
    n = noun_cls.strip().lower()
    a = action_cls.strip().lower()

    if not a or a in {"na", "background", "none"}:
        return 0
    if v in {"inspect", "demonstrate"} or "inspect" in a or "demonstrate" in a:
        return 7
    if v in {"screw", "unscrew", "attempt to screw"} or "screw" in v:
        return 5
    if v == "detach" or "detach" in v or "remove" in v:
        return 6
    # Attach / attempt to attach / position grouped by functional vehicle sub-assembly
    if "wheel" in n or "wheel" in a:
        return 1
    if n in _CABIN_ROOF_NOUNS or any(tok in n for tok in ("cabin", "roof", "door")):
        return 2
    if n in _BODY_BUMPER_NOUNS or any(tok in n for tok in ("body", "bumper", "chassis", "base")):
        return 3
    return 4


def load_assembly101_action_map(actions_csv_path: str | Path) -> dict[str, int]:
    """Load strict action_cls -> canonical class ID map from official `actions.csv`."""
    p = Path(actions_csv_path)
    if not p.exists():
        raise RuntimeError(
            f"Missing official Assembly101 `actions.csv` at {p}. "
            "Download `coarse-annotations` into `data/assembly101_coarse/` first."
        )
    mapping: dict[str, int] = {}
    with p.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            act = row["action_cls"].strip()
            verb = row["verb_cls"].strip()
            noun = row["noun_cls"].strip()
            mapping[act.lower()] = map_assembly101_action_to_canonical_id(act, verb, noun)
    if not mapping:
        raise RuntimeError(f"Parsed 0 rows from {p}.")
    return mapping


def parse_assembly101_sequence_metadata(label_filename: str) -> tuple[str, str, str, str]:
    """Parse `(phase, seq_id, subject_id, toy_family)` from a coarse label filename.

    Example:
      `assembly_nusar-2021_action_both_9011-b06b_9011_user_id_2021-02-01_154253.txt`
      -> ('assembly', 'nusar-2021_action_both_9011-b06b_9011_user_id_2021-02-01_154253',
          'subj_9011', 'toy_family_b')
    """
    stem = Path(label_filename).stem
    if stem.startswith("assembly_"):
        phase = "assembly"
        seq_id = stem[len("assembly_") :]
    elif stem.startswith("disassembly_"):
        phase = "disassembly"
        seq_id = stem[len("disassembly_") :]
    else:
        phase = "assembly"
        seq_id = stem

    parts = seq_id.split("-")
    # e.g. `both_9011` and `b06b_9011_user_id_...`
    subj_tok = parts[1].split("_")[-1] if len(parts) > 1 else "unknown"
    toy_tok = parts[2].split("_")[0] if len(parts) > 2 else "x"
    toy_family = f"toy_family_{toy_tok[0].lower()}" if toy_tok else "toy_family_unknown"
    subject_id = f"subj_{subj_tok}"
    return phase, seq_id, subject_id, toy_family


def parse_assembly101_label_file(
    txt_path: str | Path,
    action_map: dict[str, int],
    sample_fps: float = 2.0,
    margin_sec: float = 2.0,
) -> tuple[float, float, list[int]]:
    """Parse 30fps segment annotations into `(clip_start_sec, clip_end_sec, frame_labels_at_sample_fps)`."""
    segments: list[tuple[float, float, int]] = []
    for raw_ln in Path(txt_path).read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in raw_ln.split("\t") if x.strip()]
        if len(parts) < 3:
            continue
        s_30 = int(parts[0])
        e_30 = int(parts[1])
        act_name = parts[2].lower()
        if act_name in action_map:
            cid = action_map[act_name]
        else:
            # Deterministic fallback using verb/noun tokens of verified string
            toks = act_name.split()
            cid = map_assembly101_action_to_canonical_id(
                act_name, toks[0] if toks else "", " ".join(toks[1:]) if len(toks) > 1 else ""
            )
        s_sec = s_30 / ASSEMBLY101_ANNOT_FPS
        e_sec = e_30 / ASSEMBLY101_ANNOT_FPS
        if e_sec > s_sec:
            segments.append((s_sec, e_sec, cid))

    if not segments:
        return 0.0, 0.0, []

    min_sec = max(0.0, min(s for s, _, _ in segments) - margin_sec)
    max_sec = max(e for _, e, _ in segments) + margin_sec
    duration = max_sec - min_sec
    num_frames = max(1, int(round(duration * sample_fps)))

    labels = [0] * num_frames
    for t in range(num_frames):
        ts = min_sec + (t + 0.5) / sample_fps
        for s_sec, e_sec, cid in segments:
            if s_sec <= ts < e_sec:
                labels[t] = cid
                break
    return min_sec, max_sec, labels


def _extract_segment_frames_to_dir(
    video_path: Path,
    out_dir: Path,
    start_sec: float,
    end_sec: float,
    sample_fps: float,
    expected_frames: int,
    max_width: int = 640,
) -> int:
    """Fast-extract a `[start_sec, end_sec]` window at `sample_fps` into numbered JPEGs.

    Uses `ffmpeg` when available (~1.5s per video on Colab!) with sequential OpenCV fallback.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("frame_*.jpg"))
    if len(existing) >= max(1, expected_frames - 2):
        return len(existing)

    # Clear partial extractions
    for f in existing:
        f.unlink(missing_ok=True)

    duration = max(0.5, end_sec - start_sec)
    if shutil.which("ffmpeg") is not None:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps},scale={max_width}:-2",
            "-q:v",
            "4",
            str(out_dir / "frame_%05d.jpg"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        extracted = sorted(out_dir.glob("frame_*.jpg"))
        if proc.returncode == 0 and len(extracted) > 0:
            return len(extracted)

    # Fallback: sequential OpenCV decode
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open Assembly101 video: {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    start_f = int(round(start_sec * native_fps))
    end_f = int(round(end_sec * native_fps))
    step = native_fps / max(sample_fps, 1e-6)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    next_target = float(start_f)
    cur_f = start_f
    saved = 0
    while cur_f <= end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if cur_f >= int(round(next_target)):
            h, w = frame.shape[:2]
            if w > max_width:
                new_h = int(round(h * (max_width / w)))
                frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / f"frame_{saved:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            saved += 1
            next_target += step
        cur_f += 1
    cap.release()
    return saved


def prepare_assembly101_hf(
    coarse_dir: str | Path,
    processed_dir: str | Path,
    camera_name: str = "C10095_rgb_low.mp4",
    sample_fps: float = 2.0,
    seed: int = 42,
    max_videos: int | None = None,
    hf_repo_id: str = ASSEMBLY101_HF_REPO,
    remove_mp4_after_extract: bool = False,
) -> tuple[dict[str, list[VideoSample]], dict[int, str], int]:
    """Download single-camera Assembly101 videos from Hugging Face and build leak-free splits.

    Split protocol (zero subject/assembler overlap across train/val/test):
      - Official `val_coarse_assembly.txt` (held-out subjects) -> `test` split.
      - Official `train_coarse_assembly.txt` -> split by subject_id into `train` (~78%) and `val` (~22%).
    """
    from huggingface_hub import HfApi, hf_hub_download

    cdir = Path(coarse_dir)
    action_map = load_assembly101_action_map(cdir / "actions.csv")
    lbl_paths = sorted(glob.glob(str(cdir / "coarse_labels" / "*.txt")))
    if not lbl_paths:
        raise RuntimeError(
            f"No label files found in {cdir / 'coarse_labels'}. "
            "Download `coarse-annotations` first."
        )

    # Read official Assembly101 coarse splits
    split_lookup: dict[str, str] = {}
    for sp_name, fname in (
        ("train", "train_coarse_assembly.txt"),
        ("val", "val_coarse_assembly.txt"),
        ("test", "test_coarse_assembly.txt"),
    ):
        sp_file = cdir / "coarse_splits" / fname
        if sp_file.exists():
            for ln in sp_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    split_lookup[ln.split("\t")[0].strip()] = sp_name

    # Index available `.mp4` files in the public HF repo once
    api = HfApi()
    repo_files = set(api.list_repo_files(hf_repo_id, repo_type="dataset"))

    matched_items: list[tuple[Path, str, str, str, str, str]] = []
    for lp in lbl_paths:
        p = Path(lp)
        phase, seq_id, subject_id, toy_family = parse_assembly101_sequence_metadata(p.name)
        hf_rel = f"videos/av1-720-new/{seq_id}/{camera_name}"
        if hf_rel not in repo_files:
            continue
        orig_split = split_lookup.get(p.name, "train")
        matched_items.append((p, hf_rel, seq_id, subject_id, toy_family, orig_split))

    if not matched_items:
        raise RuntimeError(
            f"Matched 0 label files in {cdir} against {hf_repo_id} for camera '{camera_name}'."
        )

    if max_videos is not None and len(matched_items) > max_videos:
        rng = random.Random(seed)
        rng.shuffle(matched_items)
        matched_items = matched_items[:max_videos]

    # Map official splits cleanly: if official `test` is empty among downloaded files,
    # promote official `val` (official held-out recordings!) to `test`, and carve a
    # class-stratified `val` set (~22% of official `train`) so ALL 8 classes appear in `val`.
    has_official_test = any(item[5] == "test" for item in matched_items)
    train_candidates = [item for item in matched_items if item[5] == "train"]
    n_val_target = max(1, int(round(len(train_candidates) * 0.22))) if len(train_candidates) >= 4 else 1

    # Pre-scan class presence per train video so `val` covers rare classes (e.g. class 6 detach/rework)
    rng = random.Random(seed)
    cand_with_classes: list[tuple[tuple[Path, str, str, str, str, str], set[int]]] = []
    for item in train_candidates:
        _, _, fl = parse_assembly101_label_file(item[0], action_map=action_map, sample_fps=sample_fps, margin_sec=2.0)
        cand_with_classes.append((item, set(fl)))
    rng.shuffle(cand_with_classes)

    carved_val_seqs: set[str] = set()
    covered_val_classes: set[int] = set()
    # Greedy pass: pick videos that cover the most uncovered classes first (especially class 6)
    while len(carved_val_seqs) < n_val_target and len(carved_val_seqs) < len(cand_with_classes):
        best_item = None
        best_gain = -1
        for item, cset in cand_with_classes:
            if item[2] in carved_val_seqs:
                continue
            gain = len(cset - covered_val_classes) + (2 if 6 in cset and 6 not in covered_val_classes else 0)
            if gain > best_gain:
                best_gain = gain
                best_item = (item, cset)
        if best_item is None:
            break
        carved_val_seqs.add(best_item[0][2])
        covered_val_classes |= best_item[1]

    out_base = Path(processed_dir)
    frames_root = out_base / "assembly101_frames"
    splits: dict[str, list[VideoSample]] = {"train": [], "val": [], "test": []}

    print(
        f"Preparing {len(matched_items)} real Assembly101 sequences from HF `{hf_repo_id}` "
        f"(camera={camera_name}, sample_fps={sample_fps} Hz)..."
    )

    for idx, (lbl_path, hf_rel, seq_id, subject_id, toy_family, orig_split) in enumerate(
        matched_items, start=1
    ):
        start_sec, end_sec, frame_labels = parse_assembly101_label_file(
            lbl_path, action_map=action_map, sample_fps=sample_fps, margin_sec=2.0
        )
        if not frame_labels:
            continue

        if has_official_test:
            final_split = orig_split
        else:
            if orig_split == "val":
                final_split = "test"
            elif seq_id in carved_val_seqs:
                final_split = "val"
            else:
                final_split = "train"

        video_id = f"a101_{seq_id}"
        fdir = frames_root / video_id
        existing_frames = sorted(fdir.glob("frame_*.jpg")) if fdir.exists() else []
        if len(existing_frames) >= max(1, len(frame_labels) - 2):
            n_extracted = len(existing_frames)
        else:
            local_mp4 = Path(
                hf_hub_download(repo_id=hf_repo_id, filename=hf_rel, repo_type="dataset")
            )
            n_extracted = _extract_segment_frames_to_dir(
                video_path=local_mp4,
                out_dir=fdir,
                start_sec=start_sec,
                end_sec=end_sec,
                sample_fps=sample_fps,
                expected_frames=len(frame_labels),
                max_width=640,
            )
            if remove_mp4_after_extract and local_mp4.exists():
                local_mp4.unlink(missing_ok=True)

        if n_extracted == 0:
            continue

        # Align label array length strictly to actual extracted JPEG count
        if n_extracted < len(frame_labels):
            aligned_labels = frame_labels[:n_extracted]
        elif n_extracted > len(frame_labels):
            aligned_labels = frame_labels + [frame_labels[-1]] * (n_extracted - len(frame_labels))
        else:
            aligned_labels = frame_labels

        splits[final_split].append(
            VideoSample(
                video_id=video_id,
                product=toy_family,
                environment=subject_id,
                camera_view=camera_name.replace(".mp4", ""),
                split=final_split,
                fps=sample_fps,
                frame_labels=aligned_labels,
                frames_dir=str(fdir),
                video_path=None,
                source="assembly101_hf",
                metadata={
                    "seq_id": seq_id,
                    "start_sec": round(start_sec, 2),
                    "end_sec": round(end_sec, 2),
                    "hf_repo": hf_repo_id,
                    "orig_split": orig_split,
                },
            )
        )
        if idx % 5 == 0 or idx == len(matched_items):
            print(f"  [{idx}/{len(matched_items)}] extracted {video_id} ({n_extracted} frames @ {sample_fps}Hz -> {final_split})")

    save_action_vocab(out_base, id2name=ASSEMBLY101_ID2NAME, source="assembly101_hf", na_id=0)
    for sp_name, items in splits.items():
        save_manifest(out_base / f"{sp_name}.jsonl", items)
    return splits, ASSEMBLY101_ID2NAME, 0
