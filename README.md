# IKEA ASM Streaming Video-VLM Lab

**Online Temporal Action Segmentation, Entropy-Gated System-1/System-2 VLM Routing, Factory-Floor Robustness, and Unseen-Product Few-Shot Adaptation.**

This project studies a core applied-research problem for industrial video AI (e.g. live assembly-line monitoring at multi-Hz rates):
> **How do we turn continuous assembly-station video into accurate, temporally smooth, low-latency structured action timelines — while staying robust to occlusions, poor lighting, dropped frames, and brand-new products with minimal labeled data?**

---

## Architecture Overview

```text
Live Assembly RGB Stream (2 Hz, dev3 camera view)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ System-1 (Always-On, Streaming Online — Zero Lookahead)  │
│  1. Frozen SigLIP 2 Frame Encoder (google/siglip2-base)  │
│  2. Strictly Causal MS-TCN-lite (<400K params, TMSE)     │
│  3. Post-Hoc Val Temperature Scaling -> Calibrated H(p)  │
└───────────────────────────┬──────────────────────────────┘
                            │  Escalate ONLY Top-B% Uncertain /
                            │  Transition Windows (B ∈ {0,10,25,50,100}%)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ System-2 (Sparse Multi-Frame Semantic Reasoning)         │
│  • Qwen3-VL-4B-Instruct (Apache 2.0, Interleaved MRoPE)  │
│  • 8-frame sliding clip + `action_id` FIRST key logprobs │
│  • Val-fitted T_vlm + Log-Opinion-Pool Fusion Calibrator │
│  • r=8 Attention LoRA + merge_and_unload()               │
└───────────────────────────┬──────────────────────────────┘
                            │  Logit Fusion on Escalated Windows
                            ▼
  Structured Timeline Segments + Effective Stream FPS + Gantt / Pareto Diagnostics
```

---

## Key Scientific & Engineering Design Choices

1. **Strict Zero-Lookahead Causality (Unit-Tested):** Every dilated convolution in the online `Causal MS-TCN-lite` uses left-only padding `(2 * dilation, 0)` for `kernel_size=3`. Mutating any future frame `t >= T0` is verified by unit tests to produce `0.0` change in `logits[:, :, :T0]`. We explicitly compare against a bidirectional `Offline MS-TCN-lite` to quantify the exact **streaming causality tax**.
2. **Strict Label Verification (Zero Silent Fallbacks):** Official IKEA ASM parsing strictly reads `atomic_action_list.txt` and `gt_segments.json` and raises `RuntimeError` if missing—never silently guessing integer class IDs.
3. **Standard Temporal Action Segmentation Suite:** Goes beyond frame accuracy (`MoF`) to report **Frame Macro-F1**, **Edit Score** (normalized Levenshtein similarity), **Segmental F1@{10, 25, 50}** (greedy class-matched temporal IoU), **Boundary MAE (s)**, **Multiclass ECE**, and **Effective Stream FPS**.
4. **2-Minute Pre-Flight Audit Gate (`sanity_check_video.py`):** Verifies zero train/test video leakage, inspects exact prompts & raw JSON outputs, and checks that zero-shot models beat a `dummy_majority` baseline before spending GPU hours.
5. **Real-World Factory Stress Tests:**
   - **Perturbation Robustness:** `center_occlusion` (30% workspace block), `low_light_blur`, and `frame_drop_30` (30% frame freeze). Training-time LoRA occlusion augmentation uses strictly disjoint random box positions.
   - **Unseen-Product Few-Shot Adaptation:** Holds out `Lack_TV_Bench` completely and sweeps `K ∈ {0, 5, 10, 25}` labeled support clips (`-100` masked temporal fine-tuning).

---

## Repository Structure

```text
ikea-asm-video-vlm/
├── configs/default.yaml                     # Typed experiment hyperparameters
├── notebooks/colab_l4_ikea_asm_lab.ipynb    # Turnkey Google Colab NVIDIA L4 runner
├── scripts/
│   ├── prepare_ikea_asm.py                  # Official IKEA ASM or offline synthetic split builder
│   ├── sanity_check_video.py                # 2-minute pre-flight gate & sample inspector
│   ├── run_stage1_tcn.py                    # SigLIP 2 feature cache + Causal vs Offline MS-TCN
│   ├── run_stage2_hybrid.py                 # Entropy-gated Pareto sweep + Gantt/Pareto plots
│   ├── run_stage3_lora_and_robustness.py    # Multi-frame LoRA + robustness + few-shot curves
│   └── generate_results_report.py           # Compiles RESULTS.md + downloadable Colab zip
├── src/ikea_video_vlm/
│   ├── data/                                # IKEA ASM loader, clip windowing, video perturbations
│   ├── models/                              # SigLIP 2 extractor, Causal MS-TCN, Qwen2.5-VL, Hybrid router
│   ├── training/                            # MS-TCN + few-shot trainer, multi-frame Qwen-VL LoRA SFT
│   └── evaluation/                          # MoF/Edit/F1@{10,25,50}/B-MAE/ECE + Gantt/Pareto plots
└── tests/                                   # Unit tests (causality invariant, metrics, end-to-end)
```

---

## Quickstart

### 1. Local CPU Verification (Zero GPU Required, ~15 Seconds)

```bash
pip install -e .
python -m unittest discover -s tests -v

# Run full end-to-end synthetic assembly benchmark locally on CPU
python scripts/prepare_ikea_asm.py --source synthetic
python scripts/sanity_check_video.py --backend mock
python scripts/run_stage1_tcn.py --backend mock --epochs 15
python scripts/run_stage2_hybrid.py --backend mock --vlm-mode zero_shot
python scripts/run_stage3_lora_and_robustness.py --backend mock --tcn-epochs 15
python scripts/generate_results_report.py --output RESULTS.md
```

### 2. Google Colab NVIDIA L4 (Real IKEA ASM + SigLIP 2 + Qwen3-VL-4B-Instruct)

Open [`notebooks/colab_l4_ikea_asm_lab.ipynb`](notebooks/colab_l4_ikea_asm_lab.ipynb) in Colab with an **NVIDIA L4 (24 GB)** runtime, place official IKEA ASM annotations + `dev3` RGB videos in `data/ikea_asm_raw/`, run the pre-flight sanity gate (`Cell 3`), and execute Stages 1–3 (`Cells 4–6`).
