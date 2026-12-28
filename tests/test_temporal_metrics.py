"""Unit tests for temporal action segmentation metrics and structured clip JSON parsing."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.evaluation.temporal_metrics import (
    compute_edit_score,
    compute_multiclass_ece,
    evaluate_video_predictions,
    match_segments_at_iou,
    segment_temporal_iou,
)
from ikea_video_vlm.schemas import (
    ActionSegment,
    collapse_frame_labels_to_segments,
    parse_clip_action_json,
)


class TestTemporalMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.id2name = {0: "NA", 1: "pick up leg", 2: "spin leg", 3: "attach table leg"}

    def test_collapse_and_perfect_scores(self) -> None:
        gt = [0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 0]
        segs = collapse_frame_labels_to_segments(gt, self.id2name, fps=2.0, ignore_class_ids={0})
        self.assertEqual([s.action_id for s in segs], [1, 2, 3])
        self.assertEqual(segs[0].start_frame, 2)
        self.assertEqual(segs[0].end_frame, 5)
        self.assertAlmostEqual(compute_edit_score(segs, segs), 100.0)

        rep = evaluate_video_predictions(
            "perfect", [gt], [gt], None, self.id2name, fps=2.0, na_id=0
        )
        self.assertAlmostEqual(rep.mof_acc, 100.0)
        self.assertAlmostEqual(rep.frame_macro_f1, 100.0)
        self.assertAlmostEqual(rep.edit_score, 100.0)
        self.assertAlmostEqual(rep.f1_10, 100.0)
        self.assertAlmostEqual(rep.f1_25, 100.0)
        self.assertAlmostEqual(rep.f1_50, 100.0)
        self.assertAlmostEqual(rep.boundary_mae_sec, 0.0)

    def test_edit_score_penalizes_over_segmentation_jitter(self) -> None:
        # GT: single clean segment of action 1 -> [1]
        gt = [1, 1, 1, 1, 1, 1]
        # Pred: noisy oscillation -> [1, 2, 1, 2, 1] (5 segments vs 1)
        pred = [1, 2, 1, 2, 1, 1]
        gt_segs = collapse_frame_labels_to_segments(gt, self.id2name, fps=2.0)
        pred_segs = collapse_frame_labels_to_segments(pred, self.id2name, fps=2.0)
        # Levenshtein([1], [1,2,1,2,1]) = 4 -> (1 - 4/5) * 100 = 20.0
        self.assertAlmostEqual(compute_edit_score(gt_segs, pred_segs), 20.0, places=4)

    def test_segmental_iou_and_f1_thresholds(self) -> None:
        g = ActionSegment(1, "pick up leg", 0, 10, fps=2.0)
        # Overlap is [6, 10) = 4 frames; union is [0, 14) = 14 -> IoU = 4/14 = 0.2857
        p = ActionSegment(1, "pick up leg", 6, 14, fps=2.0)
        iou = segment_temporal_iou(g, p)
        self.assertAlmostEqual(iou, 4.0 / 14.0, places=5)

        tp25, fp25, fn25, _ = match_segments_at_iou([g], [p], iou_threshold=0.25)
        self.assertEqual((tp25, fp25, fn25), (1, 0, 0))

        tp50, fp50, fn50, _ = match_segments_at_iou([g], [p], iou_threshold=0.50)
        self.assertEqual((tp50, fp50, fn50), (0, 1, 1))

    def test_multiclass_ece(self) -> None:
        y = np.array([0, 1, 2, 0], dtype=np.int64)
        # Confidently wrong on all 4 -> ECE == 0.90
        probs = np.array(
            [
                [0.05, 0.90, 0.05],
                [0.90, 0.05, 0.05],
                [0.90, 0.05, 0.05],
                [0.05, 0.05, 0.90],
            ],
            dtype=np.float64,
        )
        ece = compute_multiclass_ece(y, probs, n_bins=10)
        self.assertAlmostEqual(ece, 0.90, places=5)

    def test_parse_clip_action_json(self) -> None:
        raw = '{"action_id": 2, "action_name": "spin leg", "is_transition": false, "reasoning": "Worker spins leg clockwise."}'
        res = parse_clip_action_json(raw, self.id2name)
        self.assertTrue(res.valid)
        self.assertTrue(res.strict_json)
        self.assertEqual(res.record.action_id, 2)

        bad = '{"action_id": 99, "action_name": "unknown", "is_transition": "no", "reasoning": ""}'
        res_bad = parse_clip_action_json(bad, self.id2name)
        self.assertFalse(res_bad.valid)


if __name__ == "__main__":
    unittest.main()
