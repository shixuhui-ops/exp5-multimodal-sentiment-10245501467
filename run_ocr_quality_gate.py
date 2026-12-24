#!/usr/bin/env python3
"""Quality aware three modality gate for text, OCR text, and CLIP image."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from run_experiments import LABELS, classifier, clean_text, load_manifest, text_feature_extractor


def expert_models():
    # Pass raw strings to every fit, including inner OOF fits. No shared vocabulary/IDF.
    return [Pipeline([("tfidf", text_feature_extractor(min_df=2)), ("classifier", classifier())]),
            Pipeline([("tfidf", text_feature_extractor(min_df=1)), ("classifier", classifier())]),
            classifier()]


def aligned(model, x):
    p = model.predict_proba(x)
    return p[:, [list(model.classes_).index(k) for k in LABELS]]


def quality_features(texts, ocr_texts, ocr_conf, clip_text, clip_image):
    feats = []
    for text, ocr, conf, ct, ci in zip(texts, ocr_texts, ocr_conf, clip_text, clip_image):
        a = set(re.findall(r"[a-z0-9]+", text.lower()))
        b = set(re.findall(r"[a-z0-9]+", ocr.lower()))
        overlap = len(a & b) / max(len(a | b), 1)
        feats.append([float(conf), float(bool(ocr)), np.log1p(len(ocr)),
                      float(len(ocr.split())), overlap, float(np.dot(ct, ci))])
    return np.asarray(feats, dtype=float)


def gate_features(probs, quality):
    entropy = []
    margins = []
    for p in probs:
        q = np.sort(p, axis=1)
        entropy.append(-(p * np.log(np.clip(p, 1e-8, 1))).sum(axis=1) / np.log(3))
        margins.append(q[:, -1] - q[:, -2])
    return np.column_stack([*probs, *entropy, *margins, quality])


def metric(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_f1": {k: float(v) for k, v in zip(
                LABELS, f1_score(y, pred, labels=LABELS, average=None))}}


def oof_base(x_text, x_ocr, x_image, y, seed, folds=4):
    split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = [np.zeros((len(y), 3)) for _ in range(3)]
    for n, (fit, pred) in enumerate(split.split(x_text, y), 1):
        models = [model.fit(x[fit], y[fit]) for model, x in
                  zip(expert_models(), (x_text, x_ocr, x_image))]
        for j, model in enumerate(models):
            out[j][pred] = aligned(model, [x_text, x_ocr, x_image][j][pred])
        print(f"gate OOF fold {n}/{folds}", flush=True)
    return out


def fit_gate(x_text, x_ocr, x_image, y, quality, seed):
    oof = oof_base(x_text, x_ocr, x_image, y, seed)
    # Choose the most confident correct expert; keep the text-expert fallback when all fail.
    preds = [np.asarray(LABELS)[p.argmax(1)] for p in oof]
    target = np.zeros(len(y), dtype=int)
    for i in range(len(y)):
        correct = [preds[j][i] == y[i] for j in range(3)]
        target[i] = int(np.argmax([oof[j][i].max() if correct[j] else -1 for j in range(3)]))
    gate = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1200,
                              random_state=seed)
    gate.fit(gate_features(oof, quality), target)
    return gate, {"oof_expert_accuracy": [float(accuracy_score(y, p)) for p in preds],
                  "gate_rows": len(y)}


def predict(gate, models, xs, quality):
    probs = [aligned(m, x) for m, x in zip(models, xs)]
    weights = gate.predict_proba(gate_features(probs, quality))
    weights = weights[:, [list(gate.classes_).index(i) for i in range(3)]]
    mixed = sum(weights[:, i, None] * probs[i] for i in range(3))
    return mixed, weights, probs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2025); ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(); out = Path("artifacts")
    cache = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    ids = list(cache["guids"].astype(str)); ct_all, ci_all = cache["text"], cache["image"]
    ocr = json.loads((out / "ocr_text.json").read_text(encoding="utf-8"))
    ocr_by_id = dict(zip(ocr["guids"], ocr["texts"])); conf_by_id = dict(zip(ocr["guids"], ocr["confidence"]))
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        root, train_rows, test_rows = load_manifest(zf)
        raw = [zf.read(f"{root}data/{r['guid']}.txt").decode("utf-8", errors="replace") for r in train_rows + test_rows]
    all_ids = [r["guid"] for r in train_rows + test_rows]; ix = {g: i for i, g in enumerate(ids)}
    select = np.asarray([ix[g] for g in all_ids]); ct_all, ci_all = ct_all[select], ci_all[select]
    text_all = np.asarray([clean_text(t) for t in raw])
    ocr_all = np.asarray([clean_text(ocr_by_id.get(g, "")) for g in all_ids])
    conf_all = np.asarray([float(conf_by_id.get(g, 0)) for g in all_ids])
    quality_all = quality_features(text_all, ocr_all, conf_all, ct_all, ci_all)
    y = np.asarray([r["tag"] for r in train_rows]); n = len(y)
    text_tr, text_te = text_all[:n], text_all[n:]
    ocr_tr, ocr_te = ocr_all[:n], ocr_all[n:]
    tr, va = train_test_split(np.arange(n), test_size=0.2, random_state=args.seed, stratify=y)
    models = [model.fit(x[tr], y[tr]) for model, x in
              zip(expert_models(), (text_tr, ocr_tr, ci_all[:n]))]
    gate, meta = fit_gate(text_tr[tr], ocr_tr[tr], ci_all[:n][tr], y[tr], quality_all[:n][tr], args.seed)
    mixed, weights, probs = predict(gate, models, [text_tr[va], ocr_tr[va], ci_all[:n][va]], quality_all[:n][va])
    yva = y[va]; results = {"quality_gate": metric(yva, np.asarray(LABELS)[mixed.argmax(1)])}
    fixed = 0.25 * probs[0] + 0.25 * probs[1] + 0.5 * probs[2]
    results["fixed_text_ocr_image"] = metric(yva, np.asarray(LABELS)[fixed.argmax(1)])
    results["mean_gate_weights"] = weights.mean(0).tolist()
    for boost in (1.05, 1.10, 1.15):
        adj = mixed.copy(); adj[:, LABELS.index("neutral")] *= boost
        results[f"quality_gate_neutral_{boost:g}"] = metric(yva, np.asarray(LABELS)[adj.argmax(1)])
    selected = max((k for k, v in results.items() if k.startswith("quality_gate") and isinstance(v, dict) and "macro_f1" in v),
                   key=lambda k: results[k]["macro_f1"])
    validation_predictions = np.asarray(LABELS)[mixed.argmax(1)]
    if selected.startswith("quality_gate_neutral_"):
        calibrated = mixed.copy()
        calibrated[:, LABELS.index("neutral")] *= float(selected.rsplit("_", 1)[1])
        validation_predictions = np.asarray(LABELS)[calibrated.argmax(1)]
    # Repeat CV uses the same quality aware gate without test labels.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=args.seed)
    fold_scores = []; fixed_fold_scores = []
    repeat_predictions = [{"gold": [], "gate": [], "fixed": [], "guids": []} for _ in range(args.repeats)]
    for split_no, (fit, test) in enumerate(outer.split(text_tr, y)):
        gate_i, _ = fit_gate(text_tr[fit], ocr_tr[fit], ci_all[:n][fit], y[fit], quality_all[:n][fit], args.seed + split_no)
        ms = [model.fit(x[fit], y[fit]) for model, x in
              zip(expert_models(), (text_tr, ocr_tr, ci_all[:n]))]
        p, _, _ = predict(gate_i, ms, [text_tr[test], ocr_tr[test], ci_all[:n][test]], quality_all[:n][test])
        fold_scores.append(metric(y[test], np.asarray(LABELS)[p.argmax(1)]))
        base_probs = [aligned(m, x) for m, x in zip(ms, [text_tr[test], ocr_tr[test], ci_all[:n][test]])]
        fixed_probs = 0.25*base_probs[0] + 0.25*base_probs[1] + 0.50*base_probs[2]
        fixed_fold_scores.append(metric(y[test], np.asarray(LABELS)[fixed_probs.argmax(1)]))
        block = repeat_predictions[split_no // 5]
        block["gold"].extend(y[test].tolist())
        block["gate"].extend(np.asarray(LABELS)[p.argmax(1)].tolist())
        block["fixed"].extend(np.asarray(LABELS)[fixed_probs.argmax(1)].tolist())
        block["guids"].extend([all_ids[i] for i in test])
    repeat_results = [{"repeat": i + 1, "gate": metric(b["gold"], b["gate"]),
                       "fixed": metric(b["gold"], b["fixed"])} for i, b in enumerate(repeat_predictions)]
    cv_mean = float(np.mean([r["gate"]["macro_f1"] for r in repeat_results]))
    cv_std = float(np.std([r["gate"]["macro_f1"] for r in repeat_results], ddof=1))
    fixed_cv_mean = float(np.mean([r["fixed"]["macro_f1"] for r in repeat_results]))
    fixed_cv_std = float(np.std([r["fixed"]["macro_f1"] for r in repeat_results], ddof=1))
    full_models = [model.fit(x, y) for model, x in zip(expert_models(), (text_tr, ocr_tr, ci_all[:n]))]
    full_gate, full_meta = fit_gate(text_tr, ocr_tr, ci_all[:n], y, quality_all[:n], args.seed)
    ptest, _, _ = predict(full_gate, full_models, [text_te, ocr_te, ci_all[n:]], quality_all[n:])
    if selected.startswith("quality_gate_neutral_"):
        ptest[:, LABELS.index("neutral")] *= float(selected.rsplit("_", 1)[1])
    pred = np.asarray(LABELS)[ptest.argmax(1)]
    with (out / "ocr_quality_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["guid", "tag"]); w.writeheader(); w.writerows({"guid": r["guid"], "tag": p} for r, p in zip(test_rows, pred))
    result = {"seed": args.seed, "validation_size": len(va), "models": results, "selected_model": selected,
              "preprocessing": "Vocabulary and IDF fitted inside every outer training split and inner OOF fit",
              "cv_aggregation": "Pool five held-out folds per repeat, then report mean/sample SD over repeats",
              "validation_guids": [all_ids[i] for i in va], "validation_gold": yva.tolist(),
              "validation_predictions": validation_predictions.tolist(),
              "repeats_detail": repeat_results, "prediction_blocks": repeat_predictions,
              "repeated_cv_macro_f1_mean": cv_mean, "repeated_cv_macro_f1_std": cv_std,
              "fixed_repeated_cv_macro_f1_mean": fixed_cv_mean,
              "fixed_repeated_cv_macro_f1_std": fixed_cv_std,
              "gate_meta": meta, "test_prediction_count": len(pred)}
    (out / "ocr_quality_gate_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in
                      {"validation_guids", "validation_gold", "validation_predictions", "prediction_blocks"}}, indent=2), flush=True)


if __name__ == "__main__": main()
