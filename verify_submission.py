"""Check final prediction provenance, OOF consistency, PDF and submission contents."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sklearn.metrics import accuracy_score, f1_score
from package_submission import FILES

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--submission-zip", type=Path,
                        help="Also compare every packaged file with this archive; optional after extraction")
    args = parser.parse_args()
    out = ROOT / "artifacts"
    canonical = (out / "probability_ensemble_test_predictions.csv").read_bytes()
    if (out / "test_predictions.csv").read_bytes() != canonical:
        raise ValueError("Standard prediction file differs from final ensemble")
    predicted = list(csv.DictReader(io.StringIO(canonical.decode("utf-8-sig"))))
    with zipfile.ZipFile(args.data_zip) as data:
        name = next(n for n in data.namelist() if n.endswith("/test_without_label.txt"))
        expected = list(csv.DictReader(io.StringIO(data.read(name).decode("utf-8-sig"))))
        train_name = next(n for n in data.namelist() if n.endswith("/train.txt"))
        training = list(csv.DictReader(io.StringIO(data.read(train_name).decode("utf-8-sig"))))
        gold_by_id = {r["guid"]: r["tag"] for r in training}
    if [x["guid"] for x in predicted] != [x["guid"] for x in expected]:
        raise ValueError("Prediction count, GUIDs or order do not match the test manifest")
    if any(x["tag"] not in {"positive", "neutral", "negative"} for x in predicted):
        raise ValueError("Invalid or empty prediction label")
    validation = list(csv.DictReader((out / "probability_ensemble_validation.csv").open(encoding="utf-8-sig")))
    metrics = json.loads((out / "probability_ensemble_results.json").read_text(encoding="utf-8"))
    gold = [x["gold"] for x in validation]
    prediction = [x["prediction"] for x in validation]
    if any(gold_by_id.get(r["guid"]) != r["gold"] for r in validation):
        raise ValueError("Saved validation labels disagree with the official training manifest")
    summary = metrics["models"]["probability_ensemble"]
    if not (np.isclose(f1_score(gold, prediction, average="macro"), summary["macro_f1"], atol=1e-12)
            and np.isclose(accuracy_score(gold, prediction), summary["accuracy"], atol=1e-12)):
        raise ValueError("Final validation predictions and summary metrics disagree")
    pdf = PdfReader(out / "report.pdf")
    if not 1 <= len(pdf.pages) <= 8:
        raise ValueError("Report must be at most 8 pages")
    if any(abs(float(p.mediabox.width) - 595.28) > 1 or
           abs(float(p.mediabox.height) - 841.89) > 1 for p in pdf.pages):
        raise ValueError("Report pages must be A4")
    text = "".join("\n".join(p.extract_text() or "" for p in pdf.pages).split())
    if any(token not in text for token in ("师旭辉", "10245501467", "多模态情感分析", "0.6686", "0.0612")):
        raise ValueError("PDF Chinese text or corrected final statistics are missing")
    urls = [a.get_object().get("/A", {}).get("/URI", "")
            for a in pdf.pages[0].get("/Annots", [])]
    if not any("github.com/shixuhui-ops/exp5-multimodal" in url for url in urls):
        raise ValueError("Missing repository link on the first report page")
    oof = json.loads((out / "ensemble_oof_cv_results.json").read_text(encoding="utf-8"))
    for block, details in zip(oof["prediction_blocks"], oof["repeats_detail"]):
        if len(set(block["guids"])) != 4000:
            raise ValueError("Each OOF repeat must cover all 4000 training IDs once")
        for model in ("ensemble", "ocr_clip"):
            value = f1_score(block["gold"], block[model], average="macro")
            if not np.isclose(value, details["models"][model]["macro_f1"], atol=1e-12):
                raise ValueError("OOF predictions and summary metrics disagree")
    bootstrap = json.loads((out / "bootstrap_ci_results.json").read_text(encoding="utf-8"))
    delta = np.mean([r["models"]["ensemble"]["macro_f1"] - r["models"]["ocr_clip"]["macro_f1"]
                     for r in oof["repeats_detail"]])
    if not np.isclose(delta, bootstrap["mean_delta_macro_f1"], atol=1e-12):
        raise ValueError("Bootstrap point estimate disagrees with repeated OOF metrics")
    ablation = json.loads((out / "final_ablation_results.json").read_text(encoding="utf-8"))
    for name, labels in ablation["predictions"].items():
        if not np.isclose(f1_score(ablation["gold"], labels, average="macro"),
                          ablation["models"][name]["macro_f1"], atol=1e-12):
            raise ValueError("Ablation metrics disagree with saved predictions")
    if (ablation["predictions"]["full_final"] != prediction or ablation["gold"] != gold
            or ablation["guids"] != [r["guid"] for r in validation]):
        raise ValueError("Ablation full model differs from the official validation predictions")
    quality = json.loads((out / "ocr_quality_gate_results.json").read_text(encoding="utf-8"))
    if "inside every" not in quality.get("preprocessing", ""):
        raise ValueError("Missing fold-local preprocessing protocol")
    for block, detail in zip(quality["prediction_blocks"], quality["repeats_detail"]):
        for name in ("gate", "fixed"):
            if len(set(block["guids"])) != 4000 or not np.isclose(
                    f1_score(block["gold"], block[name], average="macro"), detail[name]["macro_f1"], atol=1e-12):
                raise ValueError("Quality gate OOF metrics or sample coverage disagree")
        if any(gold_by_id.get(g) != label for g, label in zip(block["guids"], block["gold"])):
            raise ValueError("Quality gate OOF labels disagree with official training labels")
    gate_mean = np.mean([r["gate"]["macro_f1"] for r in quality["repeats_detail"]])
    if not np.isclose(gate_mean, quality["repeated_cv_macro_f1_mean"], atol=1e-12):
        raise ValueError("Quality gate aggregate disagrees with per-repeat metrics")
    cases = json.loads((out / "final_error_cases.json").read_text(encoding="utf-8"))["cases"]
    validation_by_id = {r["guid"]: r for r in validation}
    if not cases or any(c["guid"] not in validation_by_id or c["gold"] == c["prediction"]
                        or c["prediction"] != validation_by_id[c["guid"]]["prediction"] for c in cases):
        raise ValueError("Illustrative errors are not actual final-model validation errors")
    baseline = json.loads((out / "validation_results.json").read_text(encoding="utf-8"))
    report_tokens = [f"{m['macro_f1']:.4f}" for m in ablation["models"].values()]
    report_tokens += ["GUID" + case["guid"] for case in cases]
    report_tokens += [f"{quality['models'][quality['selected_model']]['macro_f1']:.4f}",
                      f"{quality['repeated_cv_macro_f1_mean']:.4f}",
                      f"{baseline['models']['early_fusion_augmented']['macro_f1']:.4f}"]
    if any(token not in text for token in report_tokens):
        raise ValueError("PDF is missing current ablations, error cases or rerun metrics")
    default_archive = ROOT.parent / "10245501467-师旭辉-实验五.zip"
    archive = args.submission_zip or (default_archive if default_archive.is_file() else None)
    if archive is not None:
        with zipfile.ZipFile(archive) as zf:
            prefix = "10245501467-师旭辉-实验五/"
            if zf.testzip() is not None:
                raise ValueError("Submission ZIP failed CRC check")
            if zf.read(prefix + "artifacts/test_predictions.csv") != canonical:
                raise ValueError("Submission ZIP contains stale predictions")
            if zf.read(prefix + "artifacts/report.pdf") != (out / "report.pdf").read_bytes():
                raise ValueError("Submission ZIP contains a stale PDF")
            for relative in FILES:
                if zf.read(prefix + relative.as_posix()) != (ROOT / relative).read_bytes():
                    raise ValueError(f"Submission ZIP missing/current file: {relative}")
            if any("/data/" in n or "hf-cache" in n or ".ocr-libs" in n for n in zf.namelist()):
                raise ValueError("Submission contains original data or library/model cache")
    result = {"status": "passed", "test_rows": len(predicted), "pdf_pages": len(pdf.pages),
              "prediction_source": "probability_ensemble_test_predictions.csv",
              "prediction_sha256": hashlib.sha256(canonical).hexdigest(),
              "submission_sha256": hashlib.sha256(archive.read_bytes()).hexdigest() if archive else None,
              "archive_checked": archive is not None,
              "final_ablation_metrics_match_saved_predictions": True,
              "quality_gate_oof_metrics_match_saved_predictions": True,
              "report_contains_current_ablation_and_gate_metrics": True,
              "oof_metrics_match_saved_predictions": True,
              "validation_metrics_match_saved_predictions": True,
              "bootstrap_point_estimate_matches_oof": True}
    (out / "final_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
