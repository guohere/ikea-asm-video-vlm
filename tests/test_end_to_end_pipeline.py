"""End-to-end offline CPU smoke test covering synthetic data -> TCN -> Hybrid -> Few-Shot -> Plots."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import TCNConfig
from ikea_video_vlm.data.ikea_asm import (
    build_synthetic_ikea_dataset,
    build_unseen_product_few_shot_splits,
    load_video_frames,
)
from ikea_video_vlm.data.video_perturbations import apply_video_perturbation
from ikea_video_vlm.evaluation.plots import (
    plot_action_gantt_comparison,
    plot_pareto_f1_vs_fps,
    plot_robustness_and_fewshot,
)
from ikea_video_vlm.evaluation.temporal_metrics import evaluate_video_predictions
from ikea_video_vlm.models.hybrid_gating import run_hybrid_entropy_gating
from ikea_video_vlm.models.siglip_extractor import MockSigLIPFrameExtractor
from ikea_video_vlm.models.video_vlm import MockVideoVLMEngine
from ikea_video_vlm.training.train_tcn import (
    finetune_tcn_few_shot,
    predict_tcn_sequence,
    train_ms_tcn,
)


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_synthetic_pipeline_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            splits, id2name, na_id = build_synthetic_ikea_dataset(
                processed_dir=tmp_path / "processed",
                sample_fps=2.0,
                seed=42,
                videos_per_split=(8, 4, 4),
                render_frames=True,
            )
            extractor = MockSigLIPFrameExtractor()
            vlm = MockVideoVLMEngine(mode="zero_shot", seed=42)
            sorted_ids = sorted(id2name.keys())

            def _featurize(vids):
                return [
                    extractor.extract_frames(load_video_frames(v), id2name=id2name).embeddings
                    for v in vids
                ]

            tr_embs = _featurize(splits["train"])
            va_embs = _featurize(splits["val"])
            te_embs = _featurize(splits["test"])

            cfg = TCNConfig(num_stages=2, num_layers=4, hidden_dim=32, epochs=6)
            res = train_ms_tcn(
                tr_embs,
                [v.frame_labels for v in splits["train"]],
                va_embs,
                [v.frame_labels for v in splits["val"]],
                id2name=id2name,
                cfg=cfg,
                causal=True,
                fps=2.0,
                na_id=na_id,
                seed=42,
            )

            # Evaluate Causal TCN + Hybrid gating on test split
            pareto_rows = []
            sample0 = splits["test"][0]
            frames0 = load_video_frames(sample0)
            cal_logits0, probs0, ms0 = predict_tcn_sequence(res.model, res.scaler, te_embs[0])
            tcn_pred0 = [sorted_ids[int(i)] for i in np.argmax(probs0, axis=-1)]

            for budget in (0.0, 0.25, 1.0):
                out = run_hybrid_entropy_gating(
                    sample=sample0,
                    frames=frames0,
                    tcn_calibrated_logits=cal_logits0,
                    tcn_ms_per_frame=8.5 + ms0,
                    vlm_engine=vlm,
                    id2name=id2name,
                    vlm_budget=budget,
                )
                rep = evaluate_video_predictions(
                    f"hyb_{int(budget*100)}",
                    [sample0.frame_labels],
                    [out.pred_labels],
                    [out.pred_probs],
                    id2name=id2name,
                    fps=2.0,
                    na_id=na_id,
                    effective_fps=out.effective_fps,
                    vlm_call_rate=out.vlm_calls / max(1, out.total_windows),
                )
                pareto_rows.append(rep.to_dict())

            # Test perturbation application
            occ_frames = apply_video_perturbation(frames0, "center_occlusion", {"box_frac": 0.3})
            self.assertEqual(len(occ_frames), len(frames0))

            # Test unseen-product few-shot split + adaptation
            all_vids = splits["train"] + splits["val"] + splits["test"]
            fs = build_unseen_product_few_shot_splits(
                all_vids, unseen_product="Lack_TV_Bench", k_shots_grid=(0, 5), seed=42
            )
            sup_vid = fs["support_videos"][0]
            sup_emb = extractor.extract_frames(load_video_frames(sup_vid), id2name).embeddings
            masked = [-100] * sup_vid.num_frames
            masked[:4] = sup_vid.frame_labels[:4]
            adapted = finetune_tcn_few_shot(res.model, [sup_emb], [masked], epochs=3)
            self.assertIsNotNone(adapted)

            # Generate all 3 plots and verify non-empty files
            gantt = plot_action_gantt_comparison(
                sample0.video_id,
                {"Ground Truth": sample0.frame_labels, "Causal TCN": tcn_pred0},
                id2name,
                fps=2.0,
                output_path=tmp_path / "gantt.png",
            )
            pareto = plot_pareto_f1_vs_fps(pareto_rows, tmp_path / "pareto.png")
            rob = plot_robustness_and_fewshot(
                [{"method": "causal_tcn", "perturbation": "clean", "f1_25": 75.0}],
                [{"k_shots": 0, "mof_acc": 50.0, "edit_score": 55.0, "f1_25": 48.0, "unseen_product": "Lack_TV_Bench"}],
                tmp_path / "rob.png",
            )
            for p in (gantt, pareto, rob):
                self.assertTrue(p.exists() and p.stat().st_size > 1000, msg=f"Plot {p} missing or empty")


if __name__ == "__main__":
    unittest.main()
