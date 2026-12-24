#!/usr/bin/env python3
"""OCR as a third modality: extraction, ablations, and CLIP image fusion."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

OCR_LIBS = Path(__file__).resolve().parent.parent / ".ocr-libs"
if OCR_LIBS.is_dir():
    sys.path.insert(0, str(OCR_LIBS))

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from run_experiments import LABELS, classifier, clean_text, load_manifest, text_features


def extract_ocr(zf, root, ids, cache_path):
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if list(data.get("guids", [])) == ids:
            return data["texts"], np.asarray(data["confidence"], dtype=float)
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    texts, confidence = [], []
    for i, guid in enumerate(ids, start=1):
        try:
            result, _ = engine(zf.read(f"{root}data/{guid}.jpg"))
        except Exception:
            result = None
        parts, scores = [], []
        for row in result or []:
            if len(row) >= 3 and str(row[1]).strip():
                parts.append(str(row[1]).strip())
                try:
                    scores.append(float(row[2]))
                except (TypeError, ValueError):
                    pass
        texts.append(" ".join(parts))
        confidence.append(float(np.mean(scores)) if scores else 0.0)
        if i % 250 == 0 or i == len(ids):
            print(f"OCR {i}/{len(ids)}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"guids": ids, "texts": texts, "confidence": confidence},
                                     ensure_ascii=False), encoding="utf-8")
    return texts, np.asarray(confidence)


def metric(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_f1": {k: float(v) for k, v in zip(
                LABELS, f1_score(y, pred, labels=LABELS, average=None))}}


def aligned_proba(model, x):
    p = model.predict_proba(x)
    return p[:, [list(model.classes_).index(k) for k in LABELS]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    out = Path("artifacts")
    cache = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    clip_text, clip_image = cache["text"], cache["image"]
    cache_ids = list(cache["guids"].astype(str))
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        root, train_rows, test_rows = load_manifest(zf)
        ids = [r["guid"] for r in train_rows + test_rows]
        ocr_raw, ocr_conf = extract_ocr(zf, root, ids, out / "ocr_text.json")
        raw_text = [zf.read(f"{root}data/{g}.txt").decode("utf-8", errors="replace") for g in ids]
    labels = np.asarray([r["tag"] for r in train_rows])
    id_to_clip = {g: i for i, g in enumerate(cache_ids)}
    indices = np.asarray([id_to_clip[g] for g in ids])
    clip_image, clip_text = clip_image[indices], clip_text[indices]
    n_train = len(train_rows)
    cleaned = [clean_text(t) for t in raw_text]
    ocr_text = [clean_text(t) for t in ocr_raw]
    combined_text = [f"{cleaned[i]} <ocr> {ocr_text[i]}" if ocr_text[i] else cleaned[i]
                     for i in range(len(ids))]
    tr, va = train_test_split(np.arange(n_train), test_size=0.2, random_state=args.seed,
                              stratify=labels)
    ytr, yva = labels[tr], labels[va]
    results = {}

    def fit_eval(name, xtr, xva):
        m = classifier().fit(xtr, ytr)
        pred = m.predict(xva)
        results[name] = metric(yva, pred)
        return m, aligned_proba(m, xva)

    ocr_tr, ocr_va = text_features(ocr_text[:n_train][0:0] if False else [ocr_text[i] for i in tr],
                                   [ocr_text[i] for i in va], min_df=1)
    ocr_model, ocr_prob = fit_eval("ocr_only", ocr_tr, ocr_va)
    joint_tr, joint_va = text_features([combined_text[i] for i in tr], [combined_text[i] for i in va])
    joint_model, joint_prob = fit_eval("text_plus_ocr", joint_tr, joint_va)
    text_tr, text_va = text_features([cleaned[i] for i in tr], [cleaned[i] for i in va])
    text_model = classifier().fit(text_tr, ytr)
    text_prob = aligned_proba(text_model, text_va)
    image_model = classifier().fit(clip_image[tr], ytr)
    image_prob = aligned_proba(image_model, clip_image[va])
    results["clip_image_only"] = metric(yva, np.asarray(LABELS)[image_prob.argmax(1)])
    for weight in (0.25, 0.5, 0.75):
        results[f"ocr_plus_clip_image_w{weight:g}"] = metric(
            yva, np.asarray(LABELS)[((1 - weight) * ocr_prob + weight * image_prob).argmax(1)])
        results[f"text_ocr_plus_clip_image_w{weight:g}"] = metric(
            yva, np.asarray(LABELS)[((1 - weight) * joint_prob + weight * image_prob).argmax(1)])
        if weight == 0.5:
            base = (1 - weight) * joint_prob + weight * image_prob
            for boost in (1.05, 1.10, 1.15):
                adjusted = base.copy(); adjusted[:, LABELS.index("neutral")] *= boost
                results[f"text_ocr_plus_clip_image_w0.5_neutral_{boost:g}"] = metric(
                    yva, np.asarray(LABELS)[adjusted.argmax(1)])
    # Three expert late fusion: original text, OCR text, and CLIP image.
    for wo, wi in ((0.15, 0.35), (0.25, 0.35), (0.25, 0.5), (0.4, 0.35)):
        wt = 1.0 - wo - wi
        if wt <= 0:
            continue
        p = wt * text_prob + wo * ocr_prob + wi * image_prob
        results[f"three_modal_t{wt:g}_o{wo:g}_i{wi:g}"] = metric(yva, np.asarray(LABELS)[p.argmax(1)])

    detection = {"all": len(ocr_text), "nonempty": int(sum(bool(t) for t in ocr_text)),
                 "nonempty_rate": float(np.mean([bool(t) for t in ocr_text])),
                 "mean_confidence_nonempty": float(ocr_conf[ocr_conf > 0].mean()) if np.any(ocr_conf > 0) else 0.0}
    selected = max(results, key=lambda k: results[k]["macro_f1"])
    # Fit selected family on all training rows and predict test in original order.
    all_tr_idx = np.arange(n_train)
    test_idx = np.arange(n_train, len(ids))
    full_text_tr, test_text = text_features([cleaned[i] for i in all_tr_idx], [cleaned[i] for i in test_idx])
    full_ocr_tr, test_ocr = text_features([ocr_text[i] for i in all_tr_idx], [ocr_text[i] for i in test_idx], min_df=1)
    full_joint_tr, test_joint = text_features([combined_text[i] for i in all_tr_idx], [combined_text[i] for i in test_idx])
    tm = classifier().fit(full_text_tr, labels)
    om = classifier().fit(full_ocr_tr, labels)
    jm = classifier().fit(full_joint_tr, labels)
    im = classifier().fit(clip_image[:n_train], labels)
    pt = aligned_proba(tm, test_text); po = aligned_proba(om, test_ocr)
    pj = aligned_proba(jm, test_joint); pi = aligned_proba(im, clip_image[n_train:])
    if selected.startswith("ocr_only"):
        final_pred = om.classes_[po.argmax(1)]
    elif selected.startswith("text_plus_ocr"):
        final_pred = jm.classes_[pj.argmax(1)]
    elif selected.startswith("ocr_plus_clip_image_w"):
        w = float(selected.rsplit("w", 1)[1]); final_pred = np.asarray(LABELS)[((1-w)*po+w*pi).argmax(1)]
    elif selected.startswith("text_ocr_plus_clip_image_w"):
        parts = selected.split("_w", 1)[1].split("_neutral_")
        w = float(parts[0]); probs = (1-w)*pj+w*pi
        if len(parts) > 1:
            probs[:, LABELS.index("neutral")] *= float(parts[1])
        final_pred = np.asarray(LABELS)[probs.argmax(1)]
    else:
        bits = selected.split("_"); wt, wo, wi = float(bits[2][1:]), float(bits[3][1:]), float(bits[4][1:])
        final_pred = np.asarray(LABELS)[(wt*pt + wo*po + wi*pi).argmax(1)]
    with (out / "ocr_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["guid", "tag"]); writer.writeheader()
        writer.writerows({"guid": row["guid"], "tag": pred} for row, pred in zip(test_rows, final_pred))
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["guid", "tag"]); writer.writeheader()
        writer.writerows({"guid": row["guid"], "tag": pred} for row, pred in zip(test_rows, final_pred))
    result = {"seed": args.seed, "validation_size": len(va), "ocr_detection": detection,
              "models": results, "selected_model": selected, "test_prediction_count": len(final_pred)}
    (out / "ocr_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
