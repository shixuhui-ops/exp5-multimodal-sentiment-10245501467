"""Create the course submission archive without bundling the original dataset."""
from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = [
    Path("README.md"),
    Path("requirements.txt"),
    Path("run_experiments.py"),
    Path("run_pretrained_experiments.py"),
    Path("run_dynamic_gate.py"),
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
]
ALLOWED = {"positive", "neutral", "negative"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "10245501467-师旭辉-实验五.zip")
    args = parser.parse_args()
    missing = [str(ROOT / name) for name in FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing required output(s): " + ", ".join(missing))
    prediction_path = ROOT / "artifacts/ocr_test_predictions.csv"
    if not prediction_path.is_file():
        prediction_path = ROOT / "artifacts/pretrained_test_predictions.csv"
    if not prediction_path.is_file():
        prediction_path = ROOT / "artifacts/test_predictions.csv"
    with prediction_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(row.get("tag") not in ALLOWED for row in rows):
        raise ValueError("Test predictions must contain valid sentiment labels")
    archive = args.output.resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    prefix = "10245501467-师旭辉-实验五/"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in FILES:
            zf.write(ROOT / name, prefix + name.as_posix())
        zf.write(prediction_path, prefix + "artifacts/test_predictions.csv")
    print(f"Created {archive} with {len(rows)} predictions and no source data")


if __name__ == "__main__":
    main()
