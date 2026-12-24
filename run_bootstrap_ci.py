#!/usr/bin/env python3
"""GUID-paired bootstrap and permutation test conditional on saved OOF predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_experiments import LABELS


def macro_f1(gold, prediction, weights=None):
    matrix = np.bincount(3 * gold + prediction, weights=weights, minlength=9).reshape(3, 3)
    denominator = matrix.sum(0) + matrix.sum(1)
    return float(np.divide(2 * matrix.diagonal(), denominator,
                           out=np.zeros(3), where=denominator != 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("artifacts/ensemble_oof_cv_results.json"))
    ap.add_argument("--iterations", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    if args.iterations < 100:
        ap.error("Use at least 100 resamples")
    reference_ids = data["prediction_blocks"][0]["guids"]
    if len(reference_ids) != len(set(reference_ids)):
        raise ValueError("OOF IDs must be unique within a repeat")
    label_index = {label: i for i, label in enumerate(LABELS)}
    aligned, point = [], []
    reference_gold = None
    for block in data["prediction_blocks"]:
        lookup = {guid: i for i, guid in enumerate(block["guids"])}
        if len(lookup) != len(reference_ids) or set(lookup) != set(reference_ids):
            raise ValueError("All OOF repeats must cover the same GUIDs")
        order = [lookup[guid] for guid in reference_ids]
        arrays = [np.asarray([label_index[block[name][i]] for i in order])
                  for name in ("gold", "ocr_clip", "ensemble")]
        gold, baseline, ensemble = arrays
        if reference_gold is not None and not np.array_equal(reference_gold, gold):
            raise ValueError("Labels differ for the same GUID across repeats")
        reference_gold = gold
        b, e = macro_f1(gold, baseline), macro_f1(gold, ensemble)
        summary = next(r for r in data["repeats_detail"] if r["repeat"] == block["repeat"])
        if not np.isclose(e, summary["models"]["ensemble"]["macro_f1"], atol=1e-12):
            raise ValueError("Saved ensemble labels disagree with reported metrics; rerun OOF")
        point.append({"repeat": block["repeat"], "ocr_clip_macro_f1": b,
                      "ensemble_macro_f1": e, "delta_macro_f1": e - b})
        aligned.append(arrays)
    rng = np.random.default_rng(args.seed)
    deltas = np.empty((args.iterations, len(aligned)))
    null_deltas = np.empty(args.iterations)
    observed = float(np.mean([p["delta_macro_f1"] for p in point]))
    n = len(reference_ids)
    for iteration in range(args.iterations):
        # The same GUID stays paired across methods AND repeated splits.
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        swap = rng.random(n) < 0.5
        null = []
        for repeat, (gold, baseline, ensemble) in enumerate(aligned):
            deltas[iteration, repeat] = macro_f1(gold, ensemble, weights) - macro_f1(gold, baseline, weights)
            null.append(macro_f1(gold, np.where(swap, baseline, ensemble))
                        - macro_f1(gold, np.where(swap, ensemble, baseline)))
        null_deltas[iteration] = np.mean(null)
    bootstrap_mean = deltas.mean(1)
    interval = np.quantile(bootstrap_mean, [0.025, 0.975])
    for i, p in enumerate(point):
        low, high = np.quantile(deltas[:, i], [0.025, 0.975])
        p.update(ci95_low=float(low), ci95_high=float(high))
    p_value = (1 + np.count_nonzero(np.abs(null_deltas) >= abs(observed))) / (args.iterations + 1)
    result={"iterations":args.iterations,"seed":args.seed,"point_estimates":point,
            "unique_guids": n, "mean_delta_macro_f1": observed,
            "bootstrap_delta_mean":float(bootstrap_mean.mean()),"bootstrap_ci95_low":float(interval[0]),
            "bootstrap_ci95_high":float(interval[1]),"paired_permutation_p_value":float(p_value),
            "bootstrap_method":"paired GUID cluster bootstrap; identical sample draw in all repeats",
            "p_value_method":"two-sided paired permutation; shared swap per GUID across repeats; +1 correction",
            "scope":"Conditional on saved OOF predictions and prior selection; excludes retraining and selection uncertainty. Use nested OOF to assess weight selection."}
    out=Path("artifacts/bootstrap_ci_results.json"); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
