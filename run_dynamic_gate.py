#!/usr/bin/env python3
"""Out-of-fold modality gating and repeated CV for cached CLIP embeddings."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

OPTIONAL_LIBS = Path(__file__).resolve().parent / ".pretrained-libs"
if OPTIONAL_LIBS.is_dir():
    sys.path.insert(0, str(OPTIONAL_LIBS))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split

from run_experiments import LABELS, classifier, load_manifest


class ConstantGate:
    def __init__(self, text_weight):
        self.text_weight = float(text_weight)
        self.classes_ = np.asarray([0, 1])

    def predict_proba(self, x):
        text = np.full(len(x), self.text_weight)
        return np.column_stack([1.0 - text, text])


def gate_features(text_probs: np.ndarray, image_probs: np.ndarray,
                  clip_similarity: np.ndarray | None = None) -> np.ndarray:
    """Prediction confidence and disagreement signals available at inference time."""
    eps = 1e-8
    text_sorted = np.sort(text_probs, axis=1)
    image_sorted = np.sort(image_probs, axis=1)
    text_entropy = -(text_probs * np.log(np.clip(text_probs, eps, 1))).sum(axis=1) / np.log(3)
    image_entropy = -(image_probs * np.log(np.clip(image_probs, eps, 1))).sum(axis=1) / np.log(3)
    text_pred = text_probs.argmax(axis=1)
    image_pred = image_probs.argmax(axis=1)
    features = [
        text_probs, image_probs,
        text_entropy, image_entropy,
        text_sorted[:, -1], image_sorted[:, -1],
        text_sorted[:, -1] - text_sorted[:, -2],
        image_sorted[:, -1] - image_sorted[:, -2],
        (text_pred != image_pred).astype(float),
        (text_sorted[:, -1] - image_sorted[:, -1]),
    ]
    if clip_similarity is not None:
        similarity = np.asarray(clip_similarity).reshape(-1)
        disagreement = (text_pred != image_pred).astype(float)
        features.extend([similarity, similarity * disagreement,
                         similarity * np.minimum(text_entropy, image_entropy)])
    return np.column_stack(features)


def aligned_probs(model, x):
    raw = model.predict_proba(x)
    order = [list(model.classes_).index(label) for label in LABELS]
    return raw[:, order]


def oof_probs(x_text, x_image, y, seed, folds=4):
    split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    text_p = np.zeros((len(y), 3), dtype=float)
    image_p = np.zeros((len(y), 3), dtype=float)
    for fold, (fit_idx, pred_idx) in enumerate(split.split(x_text, y), start=1):
        tm = classifier().fit(x_text[fit_idx], y[fit_idx])
        im = classifier().fit(x_image[fit_idx], y[fit_idx])
        text_p[pred_idx] = aligned_probs(tm, x_text[pred_idx])
        image_p[pred_idx] = aligned_probs(im, x_image[pred_idx])
        print(f"  gate OOF fold {fold}/{folds}", flush=True)
    return text_p, image_p


def fit_gates(x_text, x_image, y, seed, folds=4):
    p_text, p_image = oof_probs(x_text, x_image, y, seed, folds)
    # Learn the gate only where exactly one modality is correct. On examples where
    # both experts agree on correctness, their labels do not reveal which modality
    # should receive more weight.
    text_prediction = np.asarray(LABELS)[p_text.argmax(1)]
    image_prediction = np.asarray(LABELS)[p_image.argmax(1)]
    text_correct = text_prediction == y
    image_correct = image_prediction == y
    informative = text_correct != image_correct
    gate_target = text_correct[informative].astype(int)
    similarity = np.sum(x_text * x_image, axis=1)
    if len(gate_target) < 20 or len(np.unique(gate_target)) < 2:
        fallback = float(text_correct[informative].mean()) if informative.any() else float(text_correct.mean())
        gate = ConstantGate(fallback)
        similarity_gate = ConstantGate(fallback)
    else:
        gate = LogisticRegression(C=0.3, max_iter=1000,
                                  random_state=seed)
        gate.fit(gate_features(p_text[informative], p_image[informative]), gate_target)
        similarity_gate = LogisticRegression(C=0.3, max_iter=1000,
                                             random_state=seed)
        similarity_gate.fit(gate_features(p_text[informative], p_image[informative],
                                          similarity[informative]), gate_target)
    stack = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000,
                               random_state=seed)
    stack.fit(gate_features(p_text, p_image, similarity), y)
    return gate, similarity_gate, stack, {"oof_text_accuracy": float(accuracy_score(y, text_prediction)),
                  "oof_image_accuracy": float(accuracy_score(y, image_prediction)),
                  "gate_informative_text_win_rate": float(gate_target.mean()) if len(gate_target) else 0.0,
                  "gate_training_rows": int(len(gate_target)),
                  "oof_modality_disagreement_rows": int(informative.sum())}


def predict_gate(gate, text_model, image_model, x_text, x_image, use_similarity=False):
    p_text = aligned_probs(text_model, x_text)
    p_image = aligned_probs(image_model, x_image)
    similarity = np.sum(x_text * x_image, axis=1)
    features = gate_features(p_text, p_image, similarity if use_similarity else None)
    alpha = gate.predict_proba(features)[:, list(gate.classes_).index(1)]
    # Keep both modalities represented and protect against extreme gate estimates.
    alpha = np.clip(alpha, 0.05, 0.95)
    disagreement = p_text.argmax(1) != p_image.argmax(1)
    alpha = np.where(disagreement, alpha, 0.65)
    mixed = alpha[:, None] * p_text + (1.0 - alpha[:, None]) * p_image
    return mixed, alpha, p_text, p_image


def predict_stack(stack, text_model, image_model, x_text, x_image):
    p_text = aligned_probs(text_model, x_text)
    p_image = aligned_probs(image_model, x_image)
    similarity = np.sum(x_text * x_image, axis=1)
    raw = stack.predict_proba(gate_features(p_text, p_image, similarity))
    probs = raw[:, [list(stack.classes_).index(label) for label in LABELS]]
    return probs, p_text, p_image


def metric(y, prediction):
    return {"accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": float(f1_score(y, prediction, average="macro")),
            "weighted_f1": float(f1_score(y, prediction, average="weighted")),
            "per_class_f1": {label: float(value) for label, value in zip(
                LABELS, f1_score(y, prediction, labels=LABELS, average=None))}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    args = parser.parse_args()
    out = Path("artifacts")
    cache = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    embedding_ids = list(cache["guids"].astype(str))
    all_x_text, all_x_image = cache["text"], cache["image"]
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        _, train_rows, test_rows = load_manifest(zf)
    y = np.asarray([r["tag"] for r in train_rows])
    train_ids = [r["guid"] for r in train_rows]
    id_to_row = {guid: idx for idx, guid in enumerate(embedding_ids)}
    train_indices = np.asarray([id_to_row[g] for g in train_ids])
    x_text, x_image = all_x_text[train_indices], all_x_image[train_indices]

    print("Repeated stratified outer CV with inner OOF gate training", flush=True)
    outer = RepeatedStratifiedKFold(n_splits=args.outer_folds, n_repeats=args.repeats,
                                    random_state=args.seed)
    fold_rows = []
    repeat_predictions = [{"gold": [], "fixed": [], "gate": [], "similarity_gate": [], "stack": []}
                          for _ in range(args.repeats)]
    for split_no, (fit_idx, test_idx) in enumerate(outer.split(x_text, y)):
        repeat = split_no // args.outer_folds
        fold = split_no % args.outer_folds
        print(f"Outer repeat {repeat + 1}/{args.repeats}, fold {fold + 1}/{args.outer_folds}", flush=True)
        gate, similarity_gate, stack, gate_meta = fit_gates(
            x_text[fit_idx], x_image[fit_idx], y[fit_idx],
            args.seed + split_no + 1, args.inner_folds)
        text_model = classifier().fit(x_text[fit_idx], y[fit_idx])
        image_model = classifier().fit(x_image[fit_idx], y[fit_idx])
        gate_p, _, text_p, image_p = predict_gate(gate, text_model, image_model,
                                                  x_text[test_idx], x_image[test_idx])
        similarity_p, similarity_alpha, _, _ = predict_gate(
            similarity_gate, text_model, image_model, x_text[test_idx], x_image[test_idx],
            use_similarity=True)
        fixed_p = 0.65 * text_p + 0.35 * image_p
        gate_pred = np.asarray(LABELS)[gate_p.argmax(1)]
        similarity_pred = np.asarray(LABELS)[similarity_p.argmax(1)]
        fixed_pred = np.asarray(LABELS)[fixed_p.argmax(1)]
        stack_p, _, _ = predict_stack(stack, text_model, image_model,
                                      x_text[test_idx], x_image[test_idx])
        stack_pred = np.asarray(LABELS)[stack_p.argmax(1)]
        repeat_predictions[repeat]["gold"].extend(y[test_idx])
        repeat_predictions[repeat]["fixed"].extend(fixed_pred)
        repeat_predictions[repeat]["gate"].extend(gate_pred)
        repeat_predictions[repeat]["similarity_gate"].extend(similarity_pred)
        repeat_predictions[repeat]["stack"].extend(stack_pred)
        fold_rows.append({"repeat": repeat + 1, "fold": fold + 1,
                          "fixed": metric(y[test_idx], fixed_pred),
                          "dynamic_gate": metric(y[test_idx], gate_pred),
                          "similarity_gate": metric(y[test_idx], similarity_pred),
                          "class_aware_stacking": metric(y[test_idx], stack_pred),
                          "gate_mean_text_weight": float(predict_gate(gate, text_model, image_model,
                              x_text[test_idx], x_image[test_idx])[1].mean()), **gate_meta})

    repeat_scores = []
    for repeat, predictions in enumerate(repeat_predictions, start=1):
        gold = np.asarray(predictions["gold"])
        repeat_scores.append({"repeat": repeat,
                              "fixed": metric(gold, np.asarray(predictions["fixed"])),
                              "dynamic_gate": metric(gold, np.asarray(predictions["gate"])),
                              "similarity_gate": metric(gold, np.asarray(predictions["similarity_gate"])),
                              "class_aware_stacking": metric(gold, np.asarray(predictions["stack"]))})
    cv_summary = {}
    for name in ("fixed", "dynamic_gate", "similarity_gate", "class_aware_stacking"):
        for score_name in ("accuracy", "macro_f1", "weighted_f1"):
            vals = np.asarray([r[name][score_name] for r in repeat_scores])
            cv_summary[f"{name}_{score_name}_mean"] = float(vals.mean())
            cv_summary[f"{name}_{score_name}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    # Course split: fit the gate only from OOF predictions on its training partition.
    train_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                          random_state=args.seed, stratify=y)
    gate, similarity_gate, stack, gate_meta = fit_gates(
        x_text[train_idx], x_image[train_idx], y[train_idx], args.seed, args.inner_folds)
    text_model = classifier().fit(x_text[train_idx], y[train_idx])
    image_model = classifier().fit(x_image[train_idx], y[train_idx])
    gate_p, alpha, text_p, image_p = predict_gate(gate, text_model, image_model,
                                                   x_text[val_idx], x_image[val_idx])
    similarity_p, similarity_alpha, _, _ = predict_gate(
        similarity_gate, text_model, image_model, x_text[val_idx], x_image[val_idx],
        use_similarity=True)
    fixed_p = 0.65 * text_p + 0.35 * image_p
    stack_p, _, _ = predict_stack(stack, text_model, image_model,
                                  x_text[val_idx], x_image[val_idx])
    y_val = y[val_idx]
    val_gate_pred = np.asarray(LABELS)[gate_p.argmax(1)]
    val_fixed_pred = np.asarray(LABELS)[fixed_p.argmax(1)]
    fixed_calibrated_p = fixed_p.copy()
    fixed_calibrated_p[:, LABELS.index("neutral")] *= 1.10
    fixed_calibrated_pred = np.asarray(LABELS)[fixed_calibrated_p.argmax(1)]
    val_stack_pred = np.asarray(LABELS)[stack_p.argmax(1)]
    val_metrics = {"fixed_late_weight_0.35": metric(y_val, val_fixed_pred),
                   "fixed_late_weight_0.35_neutral_1.10": metric(y_val, fixed_calibrated_pred),
                   "dynamic_gate": metric(y_val, val_gate_pred),
                   "similarity_gate": metric(y_val, np.asarray(LABELS)[similarity_p.argmax(1)]),
                   "class_aware_stacking": metric(y_val, val_stack_pred),
                   "gate_mean_text_weight": float(alpha.mean()),
                   "gate_std_text_weight": float(alpha.std()),
                   "similarity_gate_mean_text_weight": float(similarity_alpha.mean()),
                   "similarity_gate_std_text_weight": float(similarity_alpha.std()),
                   "gate_meta": gate_meta}
    selected_adjustment = None
    for boost in (1.05, 1.10, 1.15, 1.20):
        adjusted = gate_p.copy()
        adjusted[:, LABELS.index("neutral")] *= boost
        prediction = np.asarray(LABELS)[adjusted.argmax(1)]
        name = f"dynamic_gate_neutral_{boost:.2f}"
        val_metrics[name] = metric(y_val, prediction)
        sim_adjusted = similarity_p.copy()
        sim_adjusted[:, LABELS.index("neutral")] *= boost
        val_metrics[f"similarity_gate_neutral_{boost:.2f}"] = metric(
            y_val, np.asarray(LABELS)[sim_adjusted.argmax(1)])
    best_candidate = max(
        val_metrics,
        key=lambda key: ((val_metrics[key]["macro_f1"]
                          if isinstance(val_metrics[key], dict) and "macro_f1" in val_metrics[key] else -1),
                         int(key.startswith("similarity_gate"))))
    is_similarity_selected = best_candidate.startswith("similarity_gate")
    selected_adjustment = None
    if best_candidate.startswith(("dynamic_gate_neutral_", "similarity_gate_neutral_")):
        selected_adjustment = float(best_candidate.rsplit("_", 1)[1])
    selected_val_probs = similarity_p.copy() if is_similarity_selected else gate_p.copy()
    if selected_adjustment is not None:
        selected_val_probs[:, LABELS.index("neutral")] *= selected_adjustment
    selected_val_pred = np.asarray(LABELS)[selected_val_probs.argmax(1)]
    selected_val_alpha = similarity_alpha if is_similarity_selected else alpha
    with (out / "dynamic_gate_validation_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["guid", "gold", "prediction", "text_weight", "text_prediction", "image_prediction"])
        for i, idx in enumerate(val_idx):
            writer.writerow([train_ids[idx], y_val[i], selected_val_pred[i], round(float(selected_val_alpha[i]), 6),
                             LABELS[text_p[i].argmax()], LABELS[image_p[i].argmax()]])

    # Refit on all labeled rows with five-fold OOF gate targets; predict the official test order.
    full_gate, full_similarity_gate, full_stack, full_gate_meta = fit_gates(x_text, x_image, y, args.seed, 5)
    full_text = classifier().fit(x_text, y)
    full_image = classifier().fit(x_image, y)
    test_indices = np.asarray([id_to_row[row["guid"]] for row in test_rows])
    test_p, test_alpha, _, _ = predict_gate(full_gate, full_text, full_image,
                                             all_x_text[test_indices], all_x_image[test_indices])
    similarity_test_p, similarity_test_alpha, _, _ = predict_gate(
        full_similarity_gate, full_text, full_image, all_x_text[test_indices], all_x_image[test_indices],
        use_similarity=True)
    test_prediction = np.asarray(LABELS)[test_p.argmax(1)]
    stack_test_p, _, _ = predict_stack(full_stack, full_text, full_image,
                                       all_x_text[test_indices], all_x_image[test_indices])
    stack_test_prediction = np.asarray(LABELS)[stack_test_p.argmax(1)]
    fixed_test_p, test_alpha, test_text_p, test_image_p = predict_gate(
        full_gate, full_text, full_image, all_x_text[test_indices], all_x_image[test_indices])
    fixed_test_p = 0.65 * test_text_p + 0.35 * test_image_p
    fixed_calibrated_test_p = fixed_test_p.copy()
    fixed_calibrated_test_p[:, LABELS.index("neutral")] *= 1.10
    test_candidates = {
        "fixed_late_weight_0.35": np.asarray(LABELS)[fixed_test_p.argmax(1)],
        "fixed_late_weight_0.35_neutral_1.10": np.asarray(LABELS)[fixed_calibrated_test_p.argmax(1)],
        "dynamic_gate": np.asarray(LABELS)[test_p.argmax(1)],
        "similarity_gate": np.asarray(LABELS)[similarity_test_p.argmax(1)],
        "class_aware_stacking": stack_test_prediction,
    }
    for boost in (1.05, 1.10, 1.15, 1.20):
        adjusted = test_p.copy()
        adjusted[:, LABELS.index("neutral")] *= boost
        test_candidates[f"dynamic_gate_neutral_{boost:.2f}"] = np.asarray(LABELS)[adjusted.argmax(1)]
        sim_adjusted = similarity_test_p.copy()
        sim_adjusted[:, LABELS.index("neutral")] *= boost
        test_candidates[f"similarity_gate_neutral_{boost:.2f}"] = np.asarray(LABELS)[sim_adjusted.argmax(1)]
    if best_candidate in test_candidates:
        test_prediction = test_candidates[best_candidate]
    else:
        test_prediction = test_candidates["dynamic_gate"]
    selected_name = best_candidate
    with (out / "dynamic_gate_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["guid", "tag"])
        writer.writeheader()
        writer.writerows({"guid": row["guid"], "tag": pred}
                         for row, pred in zip(test_rows, test_prediction))
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["guid", "tag"])
        writer.writeheader()
        writer.writerows({"guid": row["guid"], "tag": pred}
                         for row, pred in zip(test_rows, test_prediction))

    result = {"seed": args.seed, "outer_folds": args.outer_folds, "repeats": args.repeats,
              "inner_folds": args.inner_folds, "course_validation": val_metrics,
              "selected_on_course_validation": selected_name,
              "repeated_cv_summary": cv_summary, "repeated_cv_repeats": repeat_scores,
              "folds": fold_rows, "final_gate_oof": full_gate_meta,
              "final_test_count": len(test_prediction),
              "final_test_mean_text_weight": float(test_alpha.mean()),
              "final_test_mean_text_weight_with_similarity": float(similarity_test_alpha.mean())}
    (out / "dynamic_gate_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
