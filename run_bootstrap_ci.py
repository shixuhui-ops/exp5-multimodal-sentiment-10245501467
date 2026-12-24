#!/usr/bin/env python3
"""Paired bootstrap confidence interval for OOF ensemble improvement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from run_experiments import LABELS


def macro_f1(gold, pred):
    return float(f1_score(gold, pred, labels=LABELS, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("artifacts/ensemble_oof_cv_results.json"))
    ap.add_argument("--iterations", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    blocks = data["prediction_blocks"]
    rng = np.random.default_rng(args.seed)
    point = []
    for block in blocks:
        gold = np.asarray(block["gold"]); base = np.asarray(block["ocr_clip"]); ens = np.asarray(block["ensemble"])
        point.append({"repeat": block["repeat"], "ocr_clip_macro_f1": macro_f1(gold, base),
                      "ensemble_macro_f1": macro_f1(gold, ens),
                      "delta_macro_f1": macro_f1(gold, ens) - macro_f1(gold, base)})
    deltas = np.empty(args.iterations, dtype=float)
    base_scores = np.empty(args.iterations, dtype=float)
    ens_scores = np.empty(args.iterations, dtype=float)
    for it in range(args.iterations):
        repeat_deltas=[]; repeat_base=[]; repeat_ens=[]
        for block in blocks:
            gold=np.asarray(block["gold"]); base=np.asarray(block["ocr_clip"]); ens=np.asarray(block["ensemble"])
            idx=rng.integers(0,len(gold),size=len(gold))
            g=gold[idx]; b=base[idx]; e=ens[idx]
            bs=macro_f1(g,b); es=macro_f1(g,e)
            repeat_base.append(bs); repeat_ens.append(es); repeat_deltas.append(es-bs)
        base_scores[it]=np.mean(repeat_base); ens_scores[it]=np.mean(repeat_ens); deltas[it]=np.mean(repeat_deltas)
    ci=np.quantile(deltas,[.025,.975])
    p=2*min(float(np.mean(deltas<=0)),float(np.mean(deltas>=0)))
    result={"iterations":args.iterations,"seed":args.seed,"point_estimates":point,
            "mean_delta_macro_f1":float(np.mean([x["delta_macro_f1"] for x in point])),
            "bootstrap_delta_mean":float(deltas.mean()),"bootstrap_ci95_low":float(ci[0]),
            "bootstrap_ci95_high":float(ci[1]),"bootstrap_p_value":p,
            "bootstrap_ensemble_macro_f1_mean":float(ens_scores.mean()),
            "bootstrap_ocr_clip_macro_f1_mean":float(base_scores.mean()),
            "interpretation":"Positive delta means the probability ensemble improves macro-F1 over OCR+CLIP on paired OOF samples."}
    out=Path("artifacts/bootstrap_ci_results.json"); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
