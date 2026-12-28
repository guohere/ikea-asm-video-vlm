"""Unit tests for strict Causal MS-TCN zero-lookahead invariance, calibration, gating, and strict loader."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.data.ikea_asm import VideoSample, prepare_official_ikea_asm
from ikea_video_vlm.models.hybrid_gating import (
    HybridFusionCalibrator,
    run_hybrid_entropy_gating,
)
from ikea_video_vlm.models.temporal_tcn import (
    MultiStageTCN,
    TemperatureScaler,
    tmse_smoothing_loss,
)
from ikea_video_vlm.models.video_vlm import (
    MockVideoVLMEngine,
    build_video_clip_prompts,
    format_causal_history_summary,
)
from ikea_video_vlm.training.train_video_lora import (
    build_balanced_clip_sft_examples,
    compute_decision_token_weights,
)


class TestCausalTCNAndGating(unittest.TestCase):
    def test_strict_causality_zero_future_leakage(self) -> None:
        """Mutating future frames t >= t0 MUST cause 0.0 change in outputs[:, :, :t0] when causal=True."""
        torch.manual_seed(7)
        causal_net = MultiStageTCN(
            in_dim=32, num_classes=6, num_stages=2, num_layers=5, hidden_dim=24, dropout=0.0, causal=True
        )
        causal_net.eval()

        x1 = torch.randn(1, 32, 48)
        x2 = x1.clone()
        t0 = 24
        x2[:, :, t0:] = torch.randn(1, 32, 48 - t0) * 10.0 + 5.0

        with torch.no_grad():
            outs1 = causal_net(x1)
            outs2 = causal_net(x2)

        for stage_idx, (o1, o2) in enumerate(zip(outs1, outs2)):
            max_past_diff = float((o1[:, :, :t0] - o2[:, :, :t0]).abs().max().item())
            self.assertEqual(
                max_past_diff,
                0.0,
                msg=f"Stage {stage_idx} leaked future information (max_diff={max_past_diff})!",
            )
            max_future_diff = float((o1[:, :, t0:] - o2[:, :, t0:]).abs().max().item())
            self.assertGreater(max_future_diff, 1e-4)

    def test_offline_bidirectional_uses_future_context(self) -> None:
        torch.manual_seed(7)
        offline_net = MultiStageTCN(
            in_dim=32, num_classes=6, num_stages=2, num_layers=4, hidden_dim=24, dropout=0.0, causal=False
        )
        offline_net.eval()

        x1 = torch.randn(1, 32, 40)
        x2 = x1.clone()
        t0 = 20
        x2[:, :, t0:] = torch.randn(1, 32, 20) * 10.0

        with torch.no_grad():
            o1 = offline_net(x1)[-1]
            o2 = offline_net(x2)[-1]

        past_diff = float((o1[:, :, :t0] - o2[:, :, :t0]).abs().max().item())
        self.assertGreater(past_diff, 1e-4, msg="Bidirectional offline TCN should attend to future frames.")

    def test_tmse_smoothing_loss(self) -> None:
        const_logits = torch.ones(1, 4, 20)
        self.assertAlmostEqual(float(tmse_smoothing_loss(const_logits).item()), 0.0, places=6)

        jitter_logits = torch.zeros(1, 4, 20)
        jitter_logits[0, 0, 0::2] = 5.0
        jitter_logits[0, 1, 1::2] = 5.0
        self.assertGreater(float(tmse_smoothing_loss(jitter_logits).item()), 1.0)

    def test_temperature_scaler_reduces_nll(self) -> None:
        rng = np.random.default_rng(42)
        labels = rng.integers(0, 5, size=200)
        # Overconfident noisy logits (temperature ~ 3.0 needed)
        logits = rng.normal(0.0, 2.0, size=(200, 5)).astype(np.float32)
        for i, y in enumerate(labels):
            logits[i, y] += 3.5
        logits *= 4.0  # artificially overconfident

        nll_before = float(F.cross_entropy(torch.tensor(logits), torch.tensor(labels)).item())
        scaler = TemperatureScaler()
        fitted_t = scaler.fit(logits, labels)
        nll_after = float(
            F.cross_entropy(torch.tensor(scaler.scale_logits(logits)), torch.tensor(labels)).item()
        )
        self.assertGreater(fitted_t, 1.2)
        self.assertLess(nll_after, nll_before)

    def test_hybrid_gating_budget_and_fps_monotonicity(self) -> None:
        id2name = {0: "NA", 1: "pick up leg", 2: "spin leg", 3: "attach table leg"}
        sample = VideoSample(
            video_id="v0",
            product="Lack_Coffee_Table",
            environment="env_0",
            camera_view="dev3",
            split="test",
            fps=2.0,
            frame_labels=[1] * 16 + [2] * 16,
        )
        frames = [Image.new("RGB", (64, 48), (120, 120, 120)) for _ in range(32)]
        rng = np.random.default_rng(0)
        tcn_logits = rng.normal(0.0, 1.0, size=(32, 4)).astype(np.float32)
        vlm = MockVideoVLMEngine(mode="zero_shot", seed=42)

        calls = []
        fps_list = []
        for budget in (0.0, 0.25, 0.50, 1.0):
            out = run_hybrid_entropy_gating(
                sample=sample,
                frames=frames,
                tcn_calibrated_logits=tcn_logits,
                tcn_ms_per_frame=10.0,
                vlm_engine=vlm,
                id2name=id2name,
                vlm_budget=budget,
            )
            calls.append(out.vlm_calls)
            fps_list.append(out.effective_fps)

        self.assertEqual(calls[0], 0)
        self.assertEqual(calls[-1], out.total_windows)
        self.assertTrue(all(calls[i] <= calls[i + 1] for i in range(len(calls) - 1)))
        self.assertTrue(all(fps_list[i] >= fps_list[i + 1] for i in range(len(fps_list) - 1)))

    def test_hybrid_fusion_calibrator_improves_or_matches_nll(self) -> None:
        rng = np.random.default_rng(123)
        n, c = 250, 6
        y = rng.integers(0, c, size=n)
        # System-1 TCN has moderate signal; System-2 VLM has complementary signal but overconfident scale
        tcn_logits = rng.normal(0.0, 1.0, size=(n, c)).astype(np.float32)
        vlm_logits = rng.normal(0.0, 3.0, size=(n, c)).astype(np.float32)
        for i, lbl in enumerate(y):
            tcn_logits[i, lbl] += 1.6
            vlm_logits[i, lbl] += 4.2  # strong signal, overconfident scale

        cal = HybridFusionCalibrator()
        stats = cal.fit(tcn_logits, vlm_logits, y)
        self.assertGreater(stats["vlm_temperature"], 1.1)
        self.assertGreater(stats["alpha_vlm"], 0.1)
        self.assertLess(stats["alpha_vlm"], 0.95)
        self.assertLessEqual(stats["val_nll_fused"], stats["val_nll_tcn"] + 1e-5)
        self.assertLessEqual(stats["val_nll_fused"], stats["val_nll_vlm_cal"] + 1e-5)

    def test_causal_history_strictly_excludes_future_frames(self) -> None:
        id2name = {0: "NA", 1: "attach wheel", 2: "screw part", 3: "inspect toy"}
        # Frames 0..7 are attach wheel; frames 8..15 are inspect toy (future relative to start_frame=8)
        sample = VideoSample(
            video_id="v_hist",
            product="toy_family_a",
            environment="subj_1",
            camera_view="C10095",
            split="train",
            fps=2.0,
            frame_labels=[1] * 8 + [3] * 8,
        )
        # History strictly before frame 8 must contain ONLY 'attach wheel', NEVER 'inspect toy'
        hist = format_causal_history_summary(sample.frame_labels[:8], id2name, fps=2.0)
        self.assertIn("attach wheel", hist)
        self.assertNotIn("inspect toy", hist)

        # Prompt embeds causal history cleanly
        _, user_p = build_video_clip_prompts(id2name, causal_history=hist)
        self.assertIn("Prior causal workstation history", user_p)
        self.assertIn("attach wheel", user_p)

        # SFT example builder for window starting at 0 must say start of session (no future labels!)
        examples = build_balanced_clip_sft_examples(
            [sample], id2name, clip_seconds=4.0, stride_seconds=4.0, max_clips=4, history_conditioning=True
        )
        w0 = next(ex for ex in examples if ex.start_frame == 0)
        self.assertIn("start of assembly session", w0.causal_history or "")
        w1 = next(ex for ex in examples if ex.start_frame == 8)
        self.assertIn("attach wheel", w1.causal_history or "")
        self.assertNotIn("inspect toy", w1.causal_history or "")

    def test_decision_token_weights_target_action_id_and_name(self) -> None:
        tokens = [
            "<prompt>",
            '{"action_id":',
            " 5",
            ', "action_name":',
            ' "screw',
            ' part"',
            ', "is_transition":',
            " false",
            ', "reasoning":',
            ' "Worker twists screw."}',
        ]

        class _DummyTok:
            def decode(self, ids):
                return "".join(tokens[i] for i in ids)

        ids = list(range(len(tokens)))
        weights = compute_decision_token_weights(
            input_ids=ids,
            prompt_len=1,
            tokenizer=_DummyTok(),
            decision_weight=10.0,
            action_name_weight=3.0,
        )
        self.assertEqual(weights[0], 0.0)   # prompt masked
        self.assertEqual(weights[1], 1.0)   # key boilerplate
        self.assertEqual(weights[2], 10.0)  # action_id digit token gets 10x!
        self.assertEqual(weights[4], 3.0)   # action_name tokens get 3x!
        self.assertEqual(weights[5], 3.0)
        self.assertEqual(weights[7], 1.0)   # remaining JSON stays 1.0
        self.assertEqual(weights[9], 1.0)

    def test_official_loader_refuses_missing_action_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                prepare_official_ikea_asm(raw_dir=tmp, processed_dir=Path(tmp) / "out")


if __name__ == "__main__":
    unittest.main()
