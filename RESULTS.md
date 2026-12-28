# Streaming Video-VLM Temporal Action Segmentation — Experimental Results

- **Config:** `sample_fps=2.0 Hz`, `clip_seconds=4.0s` (8 frames/clip), `vlm=Qwen/Qwen3-VL-4B-Instruct`, `vision=google/siglip2-base-patch16-224` + `facebook/dinov2-base` (75% workspace crop)

## 1. Stage 1 — Cross-Environment Temporal Action Segmentation (`backend=hf`)

| Method | MoF Acc (%) | Macro-F1 (%) | Edit Score | F1@10 | F1@25 | F1@50 | Boundary MAE (s) | ECE | Effective FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy_majority` | 31.98 | 6.06 | 8.43 | 9.05 | 2.71 | 0.00 | 121.20 | 0.000 | 9999.0 |
| `siglip2_zero_shot` | 8.31 | 5.85 | 8.49 | 3.25 | 1.36 | 0.73 | 8.64 | 0.210 | 198.7 |
| `vision_linear_probe` | 42.56 | 28.14 | 12.75 | 9.30 | 5.76 | 2.55 | 9.08 | 0.052 | 196.7 |
| `causal_ms_tcn` | 39.42 | 12.74 | 21.96 | 15.92 | 10.83 | 6.37 | 38.47 | 0.089 | 197.9 |
| `offline_ms_tcn` | 43.82 | 38.93 | 41.51 | 31.30 | 23.96 | 13.69 | 11.48 | 0.075 | 198.0 |

## 2. Stage 2 — System-1 / System-2 Calibrated Entropy-Gated Pareto Frontier (`vlm_mode=lora`)

- **VLM JSON Schema Validity:** `100.0%`
- **Validation Calibrator:** `T_vlm=1.4571`, `alpha_vlm=0.28` (`val_NLL`: TCN=`1.74649`, VLM_cal=`1.95533`, Fused=`1.71892`)

| Method | VLM Call Rate | MoF Acc (%) | Macro-F1 (%) | Edit Score | F1@25 | ECE | Effective Stream FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_lora_b000` | 0% | 26.82 | 7.66 | 14.32 | 3.92 | 0.032 | 197.98 |
| `hybrid_lora_b010` | 10% | 26.58 | 7.54 | 13.82 | 5.52 | 0.030 | 25.31 |
| `hybrid_lora_b025` | 25% | 26.38 | 7.63 | 15.11 | 11.19 | 0.026 | 10.85 |
| `hybrid_lora_b050` | 50% | 28.09 | 8.83 | 20.53 | 13.58 | 0.002 | 5.59 |
| `hybrid_lora_b100` | 100% | 31.35 | 10.64 | 15.14 | 12.44 | 0.051 | 2.83 |
| `vlm_only_lora` | 100% | 29.46 | 23.23 | 29.92 | 15.73 | 0.099 | 2.88 |

![Action Timeline Comparison](outputs/plots/timeline_gantt.png)

![Streaming Pareto Curve](outputs/plots/pareto_f1_vs_fps.png)

## 3. Stage 3 — Factory-Floor Perturbation Robustness

| Method | Perturbation | MoF Acc (%) | Edit Score | F1@25 | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `causal_ms_tcn` | `clean` | 20.13 | 8.81 | 6.32 | 0.101 |
| `hybrid_25_zs` | `clean` | 20.74 | 10.28 | 6.90 | 0.104 |
| `hybrid_25_lora` | `clean` | 20.58 | 10.01 | 10.39 | 0.102 |
| `causal_ms_tcn` | `center_occlusion` | 25.55 | 12.00 | 7.94 | 0.074 |
| `hybrid_25_zs` | `center_occlusion` | 25.22 | 15.91 | 10.91 | 0.072 |
| `hybrid_25_lora` | `center_occlusion` | 25.06 | 19.32 | 12.60 | 0.066 |
| `causal_ms_tcn` | `low_light_blur` | 15.98 | 13.58 | 2.74 | 0.137 |
| `hybrid_25_zs` | `low_light_blur` | 15.93 | 13.58 | 2.74 | 0.134 |
| `hybrid_25_lora` | `low_light_blur` | 16.04 | 17.33 | 5.33 | 0.126 |
| `causal_ms_tcn` | `frame_drop_30` | 20.30 | 9.38 | 6.45 | 0.098 |
| `hybrid_25_zs` | `frame_drop_30` | 20.85 | 11.99 | 7.23 | 0.099 |
| `hybrid_25_lora` | `frame_drop_30` | 20.91 | 10.01 | 10.13 | 0.094 |

## 4. Unseen-Product (New Station) Few-Shot Adaptation

| K-Shots | Support Clips | MoF Acc (%) | Macro-F1 (%) | Edit Score | F1@25 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `K=0` | 0 | 40.68 | 18.31 | 31.00 | 18.66 |
| `K=5` | 5 | 40.43 | 18.31 | 29.44 | 19.13 |
| `K=10` | 10 | 38.61 | 17.89 | 30.31 | 18.56 |
| `K=25` | 25 | 39.59 | 18.37 | 28.99 | 16.72 |

![Robustness and Few-Shot Curves](outputs/plots/robustness_and_fewshot.png)
