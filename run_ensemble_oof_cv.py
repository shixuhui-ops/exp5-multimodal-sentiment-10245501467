#!/usr/bin/env python3
"""Repeated OOF evaluation of fixed, previously selected ensemble weights."""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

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


def evaluate_split(y, probs):
    out = {}
    for name, p in probs.items():
        q = p.copy()
        if name == "ensemble":
            q[:, LABELS.index("neutral")] *= 1.05
        out[name] = metric(y, np.asarray(LABELS)[q.argmax(1)])
    return out


def predicted_labels(name, probabilities):
    q = probabilities.copy()
    if name == "ensemble":
        q[:, LABELS.index("neutral")] *= 1.05
    return np.asarray(LABELS)[q.argmax(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    out = Path("artifacts")
    clip = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    cache_ids = list(clip["guids"].astype(str))
    clip_text_all, clip_image_all = clip["text"], clip["image"]
    ocr = json.loads((out / "ocr_text.json").read_text(encoding="utf-8"))
    ocr_by_id = dict(zip(ocr["guids"], ocr["texts"]))
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        root, train_rows, _ = load_manifest(zf)
        ids = [r["guid"] for r in train_rows]
        texts = [clean_text(zf.read(f"{root}data/{g}.txt").decode("utf-8", errors="replace")) for g in ids]
    lookup = {g: i for i, g in enumerate(cache_ids)}
    order = np.asarray([lookup[g] for g in ids])
    clip_text_all, clip_image_all = clip_text_all[order], clip_image_all[order]
    ocr_texts = [clean_text(ocr_by_id.get(g, "")) for g in ids]
    y = np.asarray([r["tag"] for r in train_rows])
    outer = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats,
                                    random_state=args.seed)
    fold_results, repeat_results = [], []
    repeat_buffers = [{name: [] for name in ("text_ocr", "clip_late", "ocr_clip", "ensemble", "gold", "guids")}
                      for _ in range(args.repeats)]
    for split_no, (fit, test) in enumerate(outer.split(np.zeros(len(y)), y)):
        repeat = split_no // args.folds
        print(f"OOF repeat {repeat+1}/{args.repeats}, fold {split_no % args.folds + 1}/{args.folds}", flush=True)
        joint_fit, joint_test = text_features([texts[i] + " <ocr> " + ocr_texts[i] for i in fit],
                                              [texts[i] + " <ocr> " + ocr_texts[i] for i in test])
        joint_model = classifier().fit(joint_fit, y[fit])
        text_model = classifier().fit(clip_text_all[fit], y[fit])
        image_model = classifier().fit(clip_image_all[fit], y[fit])
        p_joint = aligned(joint_model, joint_test)
        p_text = aligned(text_model, clip_text_all[test])
        p_image = aligned(image_model, clip_image_all[test])
        probs = {"text_ocr": p_joint,
                 "clip_late": .65*p_text + .35*p_image,
                 "ocr_clip": .5*p_joint + .5*p_image,
                 "ensemble": .25*p_joint + .25*(.65*p_text + .35*p_image) + .5*(.5*p_joint + .5*p_image)}
        gold = y[test]
        current = evaluate_split(gold, probs)
        fold_results.append({"repeat": repeat+1, "fold": split_no % args.folds + 1, "models": current})
        for name, p in probs.items(): repeat_buffers[repeat][name].extend(p.tolist())
        repeat_buffers[repeat]["gold"].extend(gold.tolist())
        repeat_buffers[repeat]["guids"].extend([ids[i] for i in test])
    prediction_blocks = []
    for r, buf in enumerate(repeat_buffers, 1):
        guids = buf.pop("guids")
        gold = np.asarray(buf.pop("gold")); probs = {k: np.asarray(v) for k, v in buf.items()}
        repeat_results.append({"repeat": r, "models": evaluate_split(gold, probs)})
        prediction_blocks.append({"repeat": r, "guids": guids, "gold": gold.tolist(),
                                  "ocr_clip": predicted_labels("ocr_clip", probs["ocr_clip"]).tolist(),
                                  "ensemble": predicted_labels("ensemble", probs["ensemble"]).tolist()})
    summary = {}
    for name in ("text_ocr", "clip_late", "ocr_clip", "ensemble"):
        vals = np.asarray([x["models"][name]["macro_f1"] for x in repeat_results])
        summary[name] = {"macro_f1_mean": float(vals.mean()),
                         "macro_f1_std": float(vals.std(ddof=1)),
                         "accuracy_mean": float(np.mean([x["models"][name]["accuracy"] for x in repeat_results])),
                         "accuracy_std": float(np.std([x["models"][name]["accuracy"] for x in repeat_results], ddof=1))}
    result = {"seed": args.seed, "folds": args.folds, "repeats": args.repeats,
              "ensemble_weights": {"text_ocr": .25, "clip_late": .25, "ocr_clip": .5, "neutral_boost": 1.05},
              "summary": summary, "repeats_detail": repeat_results, "fold_detail": fold_results,
              "prediction_blocks": prediction_blocks}
    (out / "ensemble_oof_cv_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary}, indent=2), flush=True)


if __name__ == "__main__": main()
