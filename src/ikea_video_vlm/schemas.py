"""Structured schemas for clip-level Video-VLM predictions and temporal action segments.

Design lesson carried over from Semantic_VLM v2:
  - `action_id` (or `action`) is ALWAYS the FIRST key in the JSON schema so single-pass
    log-probability extraction is conditioned purely on the video clip + prompt with
    zero drift from earlier generated tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any


@dataclass(frozen=True)
class ActionSegment:
    """Single contiguous temporal action segment in frame indices (half-open [start, end))."""

    action_id: int
    action_name: str
    start_frame: int
    end_frame: int
    fps: float = 2.0

    @property
    def start_sec(self) -> float:
        return self.start_frame / max(self.fps, 1e-6)

    @property
    def end_sec(self) -> float:
        return self.end_frame / max(self.fps, 1e-6)

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_name": self.action_name,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
        }


@dataclass(frozen=True)
class ClipActionRecord:
    """Strict structured JSON output for a multi-frame assembly clip.

    `action_id` is placed FIRST for exact single-pass token probability extraction.
    """

    action_id: int
    action_name: str
    is_transition: bool
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class ClipParseResult:
    valid: bool
    strict_json: bool
    record: ClipActionRecord | None
    errors: list[str] = field(default_factory=list)
    raw_text: str = ""


def collapse_frame_labels_to_segments(
    labels: list[int],
    id2name: dict[int, str],
    fps: float = 2.0,
    ignore_class_ids: set[int] | None = None,
) -> list[ActionSegment]:
    """Run-length encode frame-level action IDs into contiguous temporal ActionSegments."""
    if not labels:
        return []
    ignore = ignore_class_ids or set()
    segments: list[ActionSegment] = []
    cur_label = int(labels[0])
    start = 0
    for idx in range(1, len(labels)):
        lbl = int(labels[idx])
        if lbl != cur_label:
            if cur_label not in ignore:
                segments.append(
                    ActionSegment(
                        action_id=cur_label,
                        action_name=id2name.get(cur_label, f"class_{cur_label}"),
                        start_frame=start,
                        end_frame=idx,
                        fps=fps,
                    )
                )
            cur_label = lbl
            start = idx
    if cur_label not in ignore:
        segments.append(
            ActionSegment(
                action_id=cur_label,
                action_name=id2name.get(cur_label, f"class_{cur_label}"),
                start_frame=start,
                end_frame=len(labels),
                fps=fps,
            )
        )
    return segments


def _extract_json_object(raw_text: str) -> str | None:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = raw_text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(raw_text)):
        ch = raw_text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return raw_text[start : i + 1]
    return None


def parse_clip_action_json(
    raw_text: str,
    id2name: dict[int, str],
) -> ClipParseResult:
    """Validate raw VLM clip JSON against the verified IKEA ASM action vocabulary."""
    text = raw_text.strip()
    strict_json = False
    try:
        data = json.loads(text)
        strict_json = True
    except json.JSONDecodeError:
        extracted = _extract_json_object(text)
        if extracted is None:
            return ClipParseResult(False, False, None, ["No JSON object found"], raw_text)
        try:
            data = json.loads(extracted)
        except json.JSONDecodeError as exc:
            return ClipParseResult(False, False, None, [f"Malformed JSON: {exc}"], raw_text)

    if not isinstance(data, dict):
        return ClipParseResult(False, False, None, ["Expected JSON object"], raw_text)

    errors: list[str] = []
    name2id = {v.strip().lower(): k for k, v in id2name.items()}

    raw_id = data.get("action_id")
    raw_name = data.get("action_name")
    action_id: int | None = None
    action_name: str | None = None

    if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id in id2name:
        action_id = raw_id
        action_name = id2name[raw_id]
    elif isinstance(raw_name, str) and raw_name.strip().lower() in name2id:
        action_id = name2id[raw_name.strip().lower()]
        action_name = id2name[action_id]
    else:
        errors.append(f"Invalid action_id={raw_id!r} / action_name={raw_name!r}")

    is_transition = data.get("is_transition")
    if not isinstance(is_transition, bool):
        errors.append(f"Invalid is_transition={is_transition!r}; expected bool")

    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str) or len(reasoning.strip()) < 3:
        errors.append("Invalid reasoning; expected non-empty string")
    else:
        reasoning = reasoning.strip()

    if errors or action_id is None or action_name is None:
        return ClipParseResult(False, False, None, errors, raw_text)

    rec = ClipActionRecord(
        action_id=action_id,
        action_name=action_name,
        is_transition=is_transition,
        reasoning=reasoning,
    )
    return ClipParseResult(True, strict_json, rec, [], raw_text)
