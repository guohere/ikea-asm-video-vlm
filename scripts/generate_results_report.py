"""Generate scientific RESULTS.md and optional Colab downloadable .zip archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ikea_video_vlm.config import load_config


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile RESULTS.md from Stage 1-3 benchmark reports.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="RESULTS.md")
    parser.add_argument("--package-zip", default=None, help="Optional .zip path bundling RESULTS.md + outputs/.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res_dir = Path(cfg.outputs.results_dir)
    plots_dir = Path(cfg.outputs.plots_dir)

    s1 = _read_json_if_exists(res_dir / "stage1_tcn_report.json")
    s2 = _read_json_if_exists(res_dir / "stage2_hybrid_report.json")
    s3 = _read_json_if_exists(res_dir / "stage3_robustness_fewshot.json")

    lines: list[str] = [
        "# Streaming Video-VLM Temporal Action Segmentation — Experimental Results",
        "",
        f"- **Config:** `sample_fps={cfg.data.sample_fps} Hz`, `clip_seconds={cfg.data.clip_seconds}s` (8 frames/clip), `vlm={cfg.models.vlm_model_id}`, `vision={cfg.models.siglip_model_id}`"
        + (" + `facebook/dinov2-base` (75% workspace crop)" if (s1 and s1.get("dual_encoder")) else ""),
        "",
    ]

    if s1:
        lines.extend(
            [
                f"## 1. Stage 1 — Cross-Environment Temporal Action Segmentation (`backend={s1.get('backend')}`)",
                "",
                "| Method | MoF Acc (%) | Macro-F1 (%) | Edit Score | F1@10 | F1@25 | F1@50 | Boundary MAE (s) | ECE | Effective FPS |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in s1["methods"]:
            lines.append(
                f"| `{m['method']}` | {m['mof_acc']:.2f} | {m['frame_macro_f1']:.2f} | "
                f"{m['edit_score']:.2f} | {m['f1_10']:.2f} | {m['f1_25']:.2f} | {m['f1_50']:.2f} | "
                f"{m['boundary_mae_sec']:.2f} | {m['ece']:.3f} | {m['effective_fps']:.1f} |"
            )
        lines.append("")

    if s2:
        cal_info = s2.get("calibrator", {})
        lines.extend(
            [
                f"## 2. Stage 2 — System-1 / System-2 Calibrated Entropy-Gated Pareto Frontier (`vlm_mode={s2.get('vlm_mode')}`)",
                "",
                f"- **VLM JSON Schema Validity:** `{s2.get('vlm_schema_validity_pct', 0.0):.1f}%`",
                f"- **Validation Calibrator:** `T_vlm={cal_info.get('vlm_temperature', 'n/a')}`, `alpha_vlm={cal_info.get('alpha_vlm', 'n/a')}` (`val_NLL`: TCN=`{cal_info.get('val_nll_tcn')}`, VLM_cal=`{cal_info.get('val_nll_vlm_cal')}`, Fused=`{cal_info.get('val_nll_fused')}`)",
                "",
                "| Method | VLM Call Rate | MoF Acc (%) | Macro-F1 (%) | Edit Score | F1@25 | ECE | Effective Stream FPS |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        rows = list(s2["pareto"])
        if s2.get("vlm_only_reference"):
            rows.append(s2["vlm_only_reference"])
        for row in rows:
            lines.append(
                f"| `{row['method']}` | {row['vlm_call_rate']*100:.0f}% | {row['mof_acc']:.2f} | "
                f"{row['frame_macro_f1']:.2f} | {row['edit_score']:.2f} | {row['f1_25']:.2f} | "
                f"{row['ece']:.3f} | {row['effective_fps']:.2f} |"
            )
        lines.extend(
            [
                "",
                "![Action Timeline Comparison](outputs/plots/timeline_gantt.png)",
                "",
                "![Streaming Pareto Curve](outputs/plots/pareto_f1_vs_fps.png)",
                "",
            ]
        )

    if s3:
        lines.extend(
            [
                "## 3. Stage 3 — Factory-Floor Perturbation Robustness",
                "",
                "| Method | Perturbation | MoF Acc (%) | Edit Score | F1@25 | ECE |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in s3.get("robustness", []):
            lines.append(
                f"| `{row['method']}` | `{row['perturbation']}` | {row['mof_acc']:.2f} | "
                f"{row['edit_score']:.2f} | {row['f1_25']:.2f} | {row['ece']:.3f} |"
            )

        lines.extend(
            [
                "",
                "## 4. Unseen-Product (New Station) Few-Shot Adaptation",
                "",
                "| K-Shots | Support Clips | MoF Acc (%) | Macro-F1 (%) | Edit Score | F1@25 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in s3.get("few_shot", []):
            lines.append(
                f"| `K={row['k_shots']}` | {row['actual_support_clips']} | {row['mof_acc']:.2f} | "
                f"{row['frame_macro_f1']:.2f} | {row['edit_score']:.2f} | {row['f1_25']:.2f} |"
            )
        lines.extend(
            [
                "",
                "![Robustness and Few-Shot Curves](outputs/plots/robustness_and_fewshot.png)",
                "",
            ]
        )

    out_md = Path(args.output)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated results report -> {out_md}")

    if args.package_zip:
        zpath = Path(args.package_zip)
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if out_md.exists():
                zf.write(out_md, arcname=out_md.name)
            for folder in (res_dir, plots_dir):
                if folder.exists():
                    for f in folder.rglob("*"):
                        if f.is_file() and f.suffix.lower() in {".json", ".png", ".md"}:
                            zf.write(f, arcname=str(f))
        print(f"Packaged Colab results archive -> {zpath}")


if __name__ == "__main__":
    main()
