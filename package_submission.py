"""Create the course submission archive without bundling the original dataset."""
from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

from finalize_report_pdf import finalize_report

ROOT = Path(__file__).resolve().parent
FILES = [
    Path(".gitignore"),
    Path("README.md"),
    Path("requirements.txt"),
    Path("run_experiments.py"),
    Path("run_pretrained_experiments.py"),
    Path("run_dynamic_gate.py"),
    Path("run_ocr_experiments.py"),
    Path("run_reproduction.py"),
    Path("verify_submission.py"),
    Path("test_regressions.py"),
    Path("run_final_analysis.py"),
    Path("finalize_report_pdf.py"),
    Path("report.tex"),
    Path("package_submission.py"),
    Path("requirements-pretrained.txt"),
    Path("requirements-ocr.txt"),
    Path("artifacts/report.pdf"),
    Path("artifacts/pretrained_results.json"),
    Path("artifacts/pretrained_comparison.png"),
    Path("artifacts/dynamic_gate_results.json"),
    Path("artifacts/dynamic_gate_validation_predictions.csv"),
    Path("artifacts/ocr_results.json"),
    Path("artifacts/ocr_quality_gate_results.json"),
    Path("run_ocr_quality_gate.py"),
    Path("run_ocr_crop_clip.py"),
    Path("artifacts/ocr_crop_clip_results.json"),
    Path("run_probability_ensemble.py"),
    Path("run_ensemble_oof_cv.py"),
    Path("run_nested_ensemble_oof.py"),
    Path("run_bootstrap_ci.py"),
    Path("run_report_plots.py"),
    Path("artifacts/probability_ensemble_results.json"),
    Path("artifacts/ensemble_oof_cv_results.json"),
    Path("artifacts/nested_ensemble_oof_results.json"),
    Path("artifacts/bootstrap_ci_results.json"),
    Path("artifacts/model_macro_f1_comparison.png"),
    Path("artifacts/oof_repeat_distribution.png"),
    Path("artifacts/ocr_subgroup_comparison.png"),
    Path("artifacts/probability_ensemble_validation.csv"),
    Path("artifacts/validation_results.json"),
    Path("artifacts/probability_ensemble_test_predictions.csv"),
    Path("artifacts/final_ablation_results.json"),
    Path("artifacts/final_ablation_predictions.csv"),
    Path("artifacts/final_error_cases.json"),
    Path("artifacts/final_error_cases.png"),
    Path("artifacts/final_ablation_table.tex"),
    Path("artifacts/final_case_analysis.tex"),
    Path("artifacts/quality_gate_summary.tex"),
    Path("artifacts/baseline_values.tex"),
]
ALLOWED = {"positive", "neutral", "negative"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "10245501467-师旭辉-实验五.zip")
    parser.add_argument("--data-zip", type=Path, default=ROOT.parent / "project5.zip")
    args = parser.parse_args()
    missing = [str(ROOT / name) for name in FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing required output(s): " + ", ".join(missing))
    prediction_path = ROOT / "artifacts/probability_ensemble_test_predictions.csv"
    with prediction_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(row.get("tag") not in ALLOWED for row in rows):
        raise ValueError("Test predictions must contain valid sentiment labels")
    with (ROOT / "artifacts/test_predictions.csv").open(encoding="utf-8", newline="") as f:
        if list(csv.DictReader(f)) != rows:
            raise ValueError("test_predictions.csv does not match the final ensemble. Run run_probability_ensemble.py last.")
    with zipfile.ZipFile(args.data_zip) as dataset:
        manifest = next(n for n in dataset.namelist() if n.endswith("/test_without_label.txt"))
        expected = list(csv.DictReader(io.StringIO(dataset.read(manifest).decode("utf-8-sig"))))
    if [r["guid"] for r in rows] != [r["guid"] for r in expected]:
        raise ValueError("Prediction IDs/count/order differ from the official test manifest")
    archive = args.output.resolve()
    finalize_report(ROOT / "artifacts/report.pdf")
    archive.parent.mkdir(parents=True, exist_ok=True)
    prefix = "10245501467-师旭辉-实验五/"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in FILES:
            zf.write(ROOT / name, prefix + name.as_posix())
        zf.write(prediction_path, prefix + "artifacts/test_predictions.csv")
    print(f"Created {archive} with {len(rows)} predictions and no source data")


if __name__ == "__main__":
    main()
