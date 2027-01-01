"""Unit tests for temporal action segmentation metrics and structured clip JSON parsing."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.data.assembly101 import (
    ASSEMBLY101_ID2NAME,
    map_assembly101_action_to_canonical_id,
    parse_assembly101_label_file,
    parse_assembly101_sequence_metadata,
)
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

    def test_assembly101_taxonomy_and_30fps_parsing(self) -> None:
        import tempfile

        self.assertEqual(map_assembly101_action_to_canonical_id("attach wheel", "attach", "wheel"), 1)
        self.assertEqual(map_assembly101_action_to_canonical_id("attach cabin", "attach", "cabin"), 2)
        self.assertEqual(map_assembly101_action_to_canonical_id("attach bumper", "attach", "bumper"), 3)
        self.assertEqual(map_assembly101_action_to_canonical_id("attach crane arm", "attach", "crane arm"), 4)
        self.assertEqual(map_assembly101_action_to_canonical_id("screw chassis", "screw", "chassis"), 5)
        self.assertEqual(map_assembly101_action_to_canonical_id("detach wheel", "detach", "wheel"), 6)
        self.assertEqual(map_assembly101_action_to_canonical_id("inspect toy", "inspect", "toy"), 7)
        self.assertEqual(len(ASSEMBLY101_ID2NAME), 8)

        phase, seq_id, subj, fam = parse_assembly101_sequence_metadata(
            "assembly_nusar-2021_action_both_9011-b06b_9011_user_id_2021-02-01_154253.txt"
        )
        self.assertEqual(phase, "assembly")
        self.assertEqual(subj, "subj_9011")
        self.assertEqual(fam, "toy_family_b")
        self.assertTrue(seq_id.startswith("nusar-2021"))

        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / "sample.txt"
            # 30fps frame 300..450 = 10s..15s (5s attach wheel), 450..600 = 15s..20s (5s screw chassis)
            lbl.write_text("000000300\t000000450\tattach wheel\n000000450\t000000600\tscrew chassis\n", encoding="utf-8")
            s_sec, e_sec, y = parse_assembly101_label_file(
                lbl, action_map={"attach wheel": 1, "screw chassis": 5}, sample_fps=2.0, margin_sec=1.0
            )
            self.assertAlmostEqual(s_sec, 9.0)
            self.assertAlmostEqual(e_sec, 21.0)
            self.assertEqual(len(y), 24)
            self.assertEqual(y[0], 0)   # leading margin NA
            self.assertEqual(y[5], 1)   # inside attach wheel
            self.assertEqual(y[15], 5)  # inside screw chassis
            self.assertEqual(y[-1], 0)  # trailing margin NA

    def test_oof_causal_tcn_and_history_dropout_no_gt_leak(self) -> None:
        from ikea_video_vlm.config import TCNConfig
        from ikea_video_vlm.data.ikea_asm import VideoSample
        from ikea_video_vlm.training.train_tcn import compute_oof_causal_tcn_predictions
        from ikea_video_vlm.training.train_video_lora import build_balanced_clip_sft_examples

        rng = np.random.default_rng(7)
        embs = [rng.normal(size=(24, 16)).astype(np.float32) for _ in range(6)]
        lbls = [[(t // 6) % 4 for t in range(24)] for _ in range(6)]
        cfg = TCNConfig(num_stages=1, num_layers=3, hidden_dim=16, epochs=2, dropout=0.1)
        oof_preds, oof_mof = compute_oof_causal_tcn_predictions(
            train_embeddings=embs,
            train_labels=lbls,
            id2name=self.id2name,
            cfg=cfg,
            n_folds=3,
            fps=2.0,
            na_id=0,
            seed=7,
            device="cpu",
        )
        self.assertEqual(len(oof_preds), 6)
        self.assertTrue(0.0 <= oof_mof <= 100.0)
        for p, y in zip(oof_preds, lbls):
            self.assertEqual(len(p), len(y))
            self.assertTrue(all(c in self.id2name for c in p))

        # Verify pure OOF System-1 history + dropout never leaks GT labels
        dummy_samples = [
            VideoSample(
                video_id=f"vid_{i}",
                product="toy_a",
                environment="env_0",
                camera_view="overhead",
                split="train",
                fps=2.0,
                frame_labels=[1] * 20 + [2] * 20,  # GT past is action 1 ("pick up leg")
            )
            for i in range(4)
        ]
        # Distinct OOF System-1 predictions: always action 3 ("attach table leg")
        oof_sys1 = {s.video_id: [3] * 40 for s in dummy_samples}
        examples = build_balanced_clip_sft_examples(
            samples=dummy_samples,
            id2name=self.id2name,
            clip_seconds=4.0,
            stride_seconds=2.0,
            max_clips=40,
            seed=123,
            history_conditioning=True,
            system1_preds_by_video=oof_sys1,
            history_dropout_prob=0.40,
            use_gt_history_fallback=False,
        )
        dropped = sum(1 for ex in examples if ex.causal_history is None)
        kept = [ex for ex in examples if ex.causal_history is not None and ex.start_frame > 0]
        self.assertGreater(dropped, 0)
        self.assertGreater(len(kept), 0)
        for ex in kept:
            assert ex.causal_history is not None
            self.assertIn("attach table leg", ex.causal_history)
            self.assertNotIn("pick up leg", ex.causal_history)


if __name__ == "__main__":
    unittest.main()
