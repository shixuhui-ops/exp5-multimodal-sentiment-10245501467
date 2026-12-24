"""Run the full README workflow in order, stopping at the first failure."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def source_files(root):
    candidates = set(root.glob("*.py")) | set(root.glob("requirements*.txt"))
    candidates.update(root / name for name in ("README.md", "report.tex", ".gitignore"))
    return sorted(p for p in candidates if p.is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="Require already downloaded Hugging Face model cache")
    parser.add_argument("--submission-zip", type=Path,
                        default=ROOT.parent / "10245501467-师旭辉-实验五.zip")
    args = parser.parse_args()
    archive = args.data_zip.resolve()
    if not archive.is_file():
        parser.error(f"Missing dataset: {archive}")
    latex = shutil.which("xelatex")
    if not latex:
        parser.error("XeLaTeX is required for the final report")
    out = ROOT / "artifacts"
    logs = out / "reproduction_logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["MPLBACKEND"] = "Agg"
    if args.offline:
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
    submission = args.submission_zip.resolve()
    steps = [("syntax", [sys.executable, "-m", "py_compile", *[p.name for p in sorted(ROOT.glob("*.py"))]]),
             ("regressions", [sys.executable, "-m", "unittest", "-v", "test_regressions"])]
    for script, flags in [
        ("run_experiments.py", []),
        ("run_pretrained_experiments.py", ["--models", "all"]),
        ("run_dynamic_gate.py", ["--repeats", "3"]),
        ("run_ocr_experiments.py", []),
        ("run_ocr_quality_gate.py", ["--repeats", "3"]),
        ("run_ocr_crop_clip.py", []),
        ("run_probability_ensemble.py", []),
        ("run_final_analysis.py", []),
        ("run_ensemble_oof_cv.py", ["--repeats", "3", "--folds", "5"]),
        ("run_nested_ensemble_oof.py", ["--repeats", "3", "--outer-folds", "5", "--inner-folds", "3"]),
    ]:
        steps.append((script[:-3], [sys.executable, script, "--data-zip", str(archive), *flags]))
    steps.extend([
        ("bootstrap", [sys.executable, "run_bootstrap_ci.py", "--iterations", "5000"]),
        ("plots", [sys.executable, "run_report_plots.py"]),
        ("latex_pass1", [latex, "-interaction=nonstopmode", "-halt-on-error", "-output-directory=artifacts", "report.tex"]),
        ("latex_pass2", [latex, "-interaction=nonstopmode", "-halt-on-error", "-output-directory=artifacts", "report.tex"]),
        ("package", [sys.executable, "package_submission.py", "--data-zip", str(archive), "--output", str(submission)]),
        ("final_checks", [sys.executable, "verify_submission.py", "--data-zip", str(archive),
                          "--submission-zip", str(submission)]),
    ])
    cache_files = ["image_features.npz", "clip_embeddings.npz", "blip_captions.json",
                   "ocr_text.json", "clip_crop_embeddings.npz"]
    cache_present = {name: (out / name).is_file() for name in cache_files}
    optional_packages = {}
    for folder in (ROOT / ".pretrained-libs", ROOT.parent / ".ocr-libs"):
        for distribution in importlib.metadata.distributions(path=[str(folder)]):
            name = distribution.metadata.get("Name", "")
            if name.lower().replace("_", "-") in {"torch", "torchvision", "transformers", "rapidocr-onnxruntime", "onnxruntime"}:
                optional_packages[name] = distribution.version
    sources = source_files(ROOT)
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    report = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "platform": platform.platform(),
              "feature_cache_reused": any(cache_present.values()),
              "caches_present_at_start": cache_present,
              "optional_local_packages": optional_packages,
              "source_sha256": source_hashes,
              "offline": args.offline, "stages": [],
              "base_packages": {name: importlib.metadata.version(name) for name in
                                ("numpy", "scipy", "scikit-learn", "Pillow", "matplotlib", "pypdf")}}
    for index, (name, command) in enumerate(steps, 1):
        print(f"[{index}/{len(steps)}] {name}", flush=True)
        start = time.perf_counter()
        log = logs / (name + ".log")
        with log.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(command, cwd=ROOT, env=environment,
                                       stdout=handle, stderr=subprocess.STDOUT)
        report["stages"].append({"name": name, "command": command, "exit_code": completed.returncode,
                                  "elapsed_seconds": round(time.perf_counter() - start, 2),
                                  "log": str(log.relative_to(ROOT))})
        report["status"] = "running" if completed.returncode == 0 else "failed"
        (out / "reproduction_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if completed.returncode:
            print(log.read_text(encoding="utf-8", errors="replace")[-5000:], flush=True)
            raise SystemExit(completed.returncode)
        print(f"  passed ({report['stages'][-1]['elapsed_seconds']}s)", flush=True)
    changed = [p.name for p in sources if hashlib.sha256(p.read_bytes()).hexdigest() != source_hashes[p.name]]
    if changed:
        report["status"] = "failed"
        report["changed_sources_during_run"] = changed
        (out / "reproduction_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit("Sources changed during reproduction: " + ", ".join(changed))
    report["status"] = "passed"
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "reproduction_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("All README stages and final submission checks passed.", flush=True)


if __name__ == "__main__":
    main()
