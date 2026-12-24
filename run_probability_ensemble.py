#!/usr/bin/env python3
"""Controlled probability ensemble and OCR subgroup analysis."""
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from run_experiments import LABELS, classifier, clean_text, load_manifest, text_features


def aligned(model, x):
    p = model.predict_proba(x)
    return p[:, [list(model.classes_).index(k) for k in LABELS]]


def metric(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_f1": {k: float(v) for k, v in zip(
                LABELS, f1_score(y, pred, labels=LABELS, average=None))}}


def subgroup(y, pred, mask):
    return {"count": int(mask.sum()), **metric(y[mask], pred[mask])} if mask.any() else {"count": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    out = Path("artifacts")
    cache = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    clip_text_all, clip_image_all = cache["text"], cache["image"]
    cache_ids = list(cache["guids"].astype(str))
    ocr = json.loads((out / "ocr_text.json").read_text(encoding="utf-8"))
    ocr_text_by_id = dict(zip(ocr["guids"], ocr["texts"]))
    ocr_conf_by_id = dict(zip(ocr["guids"], ocr["confidence"]))
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        root, train_rows, test_rows = load_manifest(zf)
        all_rows = train_rows + test_rows
        ids = [r["guid"] for r in all_rows]
        texts = [clean_text(zf.read(f"{root}data/{g}.txt").decode("utf-8", errors="replace")) for g in ids]
    lookup = {g: i for i, g in enumerate(cache_ids)}
    order = np.asarray([lookup[g] for g in ids])
    clip_text_all, clip_image_all = clip_text_all[order], clip_image_all[order]
    ocr_texts = [clean_text(ocr_text_by_id.get(g, "")) for g in ids]
    ocr_nonempty = np.asarray([bool(t.strip()) for t in ocr_texts])
    ocr_conf = np.asarray([float(ocr_conf_by_id.get(g, 0.0)) for g in ids])
    n = len(train_rows); y = np.asarray([r["tag"] for r in train_rows])
    tr, va = train_test_split(np.arange(n), test_size=.2, random_state=args.seed, stratify=y)

    text_tr, text_va = text_features([texts[i] for i in tr], [texts[i] for i in va])
    joint_tr, joint_va = text_features([texts[i] + " <ocr> " + ocr_texts[i] for i in tr],
                                       [texts[i] + " <ocr> " + ocr_texts[i] for i in va])
    tm = classifier().fit(text_tr, y[tr])
    jm = classifier().fit(joint_tr, y[tr])
    cm_t = classifier().fit(clip_text_all[:n][tr], y[tr])
    cm_i = classifier().fit(clip_image_all[:n][tr], y[tr])
    probs = {
        "text_ocr": aligned(jm, joint_va),
        "clip_late": .65 * aligned(cm_t, clip_text_all[:n][va]) + .35 * aligned(cm_i, clip_image_all[:n][va]),
        "ocr_clip": .50 * aligned(jm, joint_va) + .50 * aligned(cm_i, clip_image_all[:n][va]),
        "clip_text": aligned(cm_t, clip_text_all[:n][va]),
        "clip_image": aligned(cm_i, clip_image_all[:n][va]),
    }
    results = {name: metric(y[va], np.asarray(LABELS)[p.argmax(1)]) for name, p in probs.items()}
    best = (None, -1.0, None)
    grid = np.arange(0, 1.01, .25)
    for a in grid:  # text+OCR model
        for b in grid:  # CLIP late model
            for c in grid:  # OCR+image model
                if a + b + c > 1.0001:
                    continue
                d = 1.0 - a - b - c
                p = a * probs["text_ocr"] + b * probs["clip_late"] + c * probs["ocr_clip"] + d * probs["clip_image"]
                for neutral_boost in (1.0, 1.05, 1.10):
                    q = p.copy(); q[:, LABELS.index("neutral")] *= neutral_boost
                    score = f1_score(y[va], np.asarray(LABELS)[q.argmax(1)], average="macro")
                    if score > best[1]:
                        best = ((float(a), float(b), float(c), float(d), float(neutral_boost)), float(score), q)
    weights, score, best_p = best
    best_pred = np.asarray(LABELS)[best_p.argmax(1)]
    results["probability_ensemble"] = metric(y[va], best_pred)
    nonempty_val = ocr_nonempty[va]
    results["ocr_subgroups"] = {"with_text": subgroup(y[va], best_pred, nonempty_val),
                                "without_text": subgroup(y[va], best_pred, ~nonempty_val),
                                "with_text_count": int(nonempty_val.sum()),
                                "without_text_count": int((~nonempty_val).sum()),
                                "mean_confidence_with_text": float(ocr_conf[va][nonempty_val].mean()) if nonempty_val.any() else 0.0}
    with (out / "probability_ensemble_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["guid", "gold", "prediction", "ocr_nonempty", "ocr_confidence"])
        for i, idx in enumerate(va):
            w.writerow([train_rows[idx]["guid"], y[va][i], best_pred[i], bool(nonempty_val[i]), float(ocr_conf[idx])])

    # Refit component models on all labels and predict the official test order.
    full_text, test_text = text_features(texts[:n], texts[n:])
    full_joint, test_joint = text_features([texts[i] + " <ocr> " + ocr_texts[i] for i in range(n)],
                                           [texts[i] + " <ocr> " + ocr_texts[i] for i in range(n, len(ids))])
    fm_j = classifier().fit(full_joint, y); fm_t = classifier().fit(clip_text_all[:n], y); fm_i = classifier().fit(clip_image_all[:n], y)
    p_joint = aligned(fm_j, test_joint)
    p_late = .65 * aligned(fm_t, clip_text_all[n:]) + .35 * aligned(fm_i, clip_image_all[n:])
    p_ocr = .5 * p_joint + .5 * aligned(fm_i, clip_image_all[n:])
    p_img = aligned(fm_i, clip_image_all[n:])
    a, b, c, d, boost = weights
    test_p = a*p_joint + b*p_late + c*p_ocr + d*p_img
    test_p[:, LABELS.index("neutral")] *= boost
    test_pred = np.asarray(LABELS)[test_p.argmax(1)]
    for path in (out / "probability_ensemble_test_predictions.csv", out / "test_predictions.csv"):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["guid", "tag"]); w.writeheader()
            w.writerows({"guid": r["guid"], "tag": p} for r, p in zip(test_rows, test_pred))
    result = {"seed": args.seed, "validation_size": len(va), "models": results,
              "selected_weights": {"text_ocr": a, "clip_late": b, "ocr_clip": c,
                                   "clip_image": d, "neutral_boost": boost},
              "test_prediction_count": len(test_pred)}
    (out / "probability_ensemble_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
