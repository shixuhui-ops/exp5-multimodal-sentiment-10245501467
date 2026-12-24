#!/usr/bin/env python3
"""Reproducible CPU baselines and fusion experiments for Experiment 5."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

SEED = 2025
LABELS = ["negative", "neutral", "positive"]
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
USER_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
SPACE_RE = re.compile(r"\s+")


def decode_text(raw: bytes) -> str:
    # The corpus contains occasional legacy-encoded bytes; preserve valid UTF-8 first.
    return raw.decode("utf-8", errors="replace").replace("\ufffd", " ").strip()


def clean_text(text: str) -> str:
    text = html.unescape(text).lower()
    text = URL_RE.sub(" URL ", text)
    text = USER_RE.sub(" USER ", text)
    text = re.sub(r"^\s*rt\s+", " ", text)
    return SPACE_RE.sub(" ", text).strip()


def image_vector(image: Image.Image) -> np.ndarray:
    """Compact HOG-like edge histogram plus HSV histograms, all from Pillow/NumPy."""
    image = ImageOps.fit(image.convert("RGB"), (64, 64), method=Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) * (9.0 / np.pi)) % 9.0
    hog = []
    for y in range(0, 64, 8):
        for x in range(0, 64, 8):
            a = angle[y:y + 8, x:x + 8].ravel()
            m = mag[y:y + 8, x:x + 8].ravel()
            lo = np.floor(a).astype(np.int32) % 9
            frac = a - np.floor(a)
            hist = np.bincount(lo, weights=m * (1.0 - frac), minlength=9)
            hist += np.bincount((lo + 1) % 9, weights=m * frac, minlength=9)
            hog.extend(hist)
    hsv = np.asarray(image.convert("HSV"), dtype=np.uint8)
    color = []
    for channel, bins, value_range in ((0, 18, (0, 256)), (1, 12, (0, 256)), (2, 12, (0, 256))):
        hist, _ = np.histogram(hsv[:, :, channel], bins=bins, range=value_range)
        hist = hist.astype(np.float32)
        hist /= max(float(hist.sum()), 1.0)
        color.extend(hist)
    # Spatially pooled RGB retains broad scene/color-layout information.
    pooled = rgb.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3)).ravel()
    return normalize(np.asarray([*hog, *color, *pooled], dtype=np.float32)[None, :])[0]


def augmented_image_vector(image: Image.Image, index: int) -> np.ndarray:
    # A deterministic, mild augmentation set: flip, small brightness and color changes.
    view = ImageOps.mirror(image) if index % 2 == 0 else image.copy()
    if index % 3 == 0:
        view = ImageEnhance.Brightness(view).enhance(0.92)
    else:
        view = ImageEnhance.Color(view).enhance(1.08)
    return image_vector(view)


def load_manifest(zf: zipfile.ZipFile):
    root = next(n[:-len("train.txt")] for n in zf.namelist() if n.endswith("/train.txt"))
    def read_csv(name):
        rows = csv.DictReader(io.StringIO(zf.read(root + name).decode("utf-8-sig")))
        return list(rows)
    train = read_csv("train.txt")
    test = read_csv("test_without_label.txt")
    return root, train, test


def get_text(zf, root, guid):
    return decode_text(zf.read(f"{root}data/{guid}.txt"))


def get_image_features(zf, root, guids, cache_path, archive_path):
    signature = hashlib.sha256((str(archive_path.resolve()) + str(archive_path.stat().st_size) +
                                str(archive_path.stat().st_mtime_ns)).encode()).hexdigest()
    ordered = list(dict.fromkeys(guids))
    if cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=False)
            if str(data["signature"]) == signature and list(data["guids"].astype(str)) == ordered:
                print(f"Loaded image feature cache: {cache_path}", flush=True)
                return data["features"].astype(np.float32)
        except (ValueError, KeyError, OSError):
            pass
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.empty((len(ordered), 64 * 64 // 64 * 9 + 42 + 8 * 8 * 3), dtype=np.float32)
    start = time.time()
    for i, guid in enumerate(ordered):
        with Image.open(io.BytesIO(zf.read(f"{root}data/{guid}.jpg"))) as im:
            matrix[i] = image_vector(im)
        if (i + 1) % 500 == 0:
            print(f"Image features {i + 1}/{len(ordered)}", flush=True)
    np.savez_compressed(cache_path, signature=signature, guids=np.asarray(ordered), features=matrix)
    print(f"Extracted {len(ordered)} images in {time.time()-start:.1f}s", flush=True)
    return matrix


def text_feature_extractor(min_df=2):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=90000,
                           sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=min_df,
                           max_features=110000, sublinear_tf=True, strip_accents="unicode")
    return FeatureUnion([("word", word), ("char", char)])


def text_features(train_texts, other_texts, min_df=2):
    extractor = text_feature_extractor(min_df)
    return extractor.fit_transform(train_texts).tocsr(), extractor.transform(other_texts).tocsr()


def augmented_fusion_training(text, image, augmented_image, labels, weight=0.35):
    """Duplicate paired training rows, preserving original/augmented sample order."""
    if text.shape[0] != len(labels) or image.shape != augmented_image.shape or image.shape[0] != len(labels):
        raise ValueError("Text, image, augmentation and labels must describe the same training rows")
    features = hstack([vstack([text, text], format="csr"),
                       csr_matrix(np.vstack([image, augmented_image]) * weight)], format="csr")
    return features, np.concatenate([labels, labels])


def classifier(c=2.0):
    return LogisticRegression(C=c, class_weight="balanced", max_iter=800, solver="lbfgs",
                              random_state=SEED)


def svm_classifier(c=1.0):
    return LinearSVC(C=c, class_weight="balanced", random_state=SEED, max_iter=5000)


def scores(y_true, pred):
    return {"accuracy": float(accuracy_score(y_true, pred)),
            "macro_f1": float(f1_score(y_true, pred, average="macro")),
            "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
            "per_class_f1": {k: float(v) for k, v in zip(LABELS, f1_score(y_true, pred, labels=LABELS, average=None))}}


def evaluate(y, pred):
    return {**scores(y, pred), "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
            "classification_report": classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)}


def main():
    global SEED
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--validation-size", type=float, default=0.2)
    args = parser.parse_args()
    SEED = args.seed
    archive = args.data_zip.resolve()
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        root, rows, test_rows = load_manifest(zf)
        labels = np.asarray([r["tag"] for r in rows])
        guids = [r["guid"] for r in rows]
        test_guids = [r["guid"] for r in test_rows]
        if set(labels) != set(LABELS):
            raise ValueError(f"Unexpected labels: {Counter(labels)}")
        all_guids = guids + test_guids
        image_all = get_image_features(zf, root, all_guids, out / "image_features.npz", archive)
        raw_all = [get_text(zf, root, g) for g in all_guids]

        train_idx, val_idx = train_test_split(np.arange(len(rows)), test_size=args.validation_size,
                                              random_state=SEED, stratify=labels)
        raw_train = [raw_all[i] for i in train_idx]
        raw_val = [raw_all[i] for i in val_idx]
        cleaned_train = [clean_text(t) for t in raw_train]
        cleaned_val = [clean_text(t) for t in raw_val]
        y_train, y_val = labels[train_idx], labels[val_idx]
        im_train, im_val = image_all[train_idx], image_all[val_idx]
        results, predictions = {}, {}

        print("Fitting raw-text baseline", flush=True)
        tx_raw, vx_raw = text_features(raw_train, raw_val)
        model = classifier().fit(tx_raw, y_train)
        predictions["text_raw"] = model.predict(vx_raw)
        results["text_raw"] = evaluate(y_val, predictions["text_raw"])

        print("Fitting cleaned-text baseline", flush=True)
        tx, vx = text_features(cleaned_train, cleaned_val)
        text_model = classifier().fit(tx, y_train)
        text_prob = text_model.predict_proba(vx)
        predictions["text_clean"] = text_model.classes_[text_prob.argmax(axis=1)]
        results["text_clean"] = evaluate(y_val, predictions["text_clean"])

        print("Fitting image-only baseline", flush=True)
        image_model = classifier().fit(im_train, y_train)
        image_prob = image_model.predict_proba(im_val)
        predictions["image_only"] = image_model.classes_[image_prob.argmax(axis=1)]
        results["image_only"] = evaluate(y_val, predictions["image_only"])

        print("Fitting early-fusion weight sweep", flush=True)
        fusion_probs = {}
        for weight in (0.15, 0.35, 0.7, 1.2):
            fused_train = hstack([tx, csr_matrix(im_train * weight)], format="csr")
            fused_val = hstack([vx, csr_matrix(im_val * weight)], format="csr")
            m = classifier().fit(fused_train, y_train)
            pr = m.predict_proba(fused_val)
            key = f"early_fusion_w{weight:g}"
            pred = m.classes_[pr.argmax(axis=1)]
            predictions[key] = pred
            results[key] = evaluate(y_val, pred)
            fusion_probs[weight] = pr

        print("Fitting late-fusion weight sweep", flush=True)
        late_probs = {}
        for weight in (0.2, 0.35, 0.5, 0.65, 0.8):
            pr = (1.0 - weight) * text_prob + weight * image_prob
            pred = text_model.classes_[pr.argmax(axis=1)]
            key = f"late_fusion_w{weight:g}"
            predictions[key] = pred
            results[key] = evaluate(y_val, pred)
            late_probs[weight] = pr
        # Threshold calibration addresses the underrepresented neutral class using validation data.
        for weight in (0.2, 0.35, 0.5):
            base = (1.0 - weight) * text_prob + weight * image_prob
            for neutral_boost in (1.1, 1.25, 1.5, 1.75, 2.0):
                adjusted = base.copy()
                adjusted[:, list(text_model.classes_).index("neutral")] *= neutral_boost
                key = f"late_adjust_w{weight:g}_n{neutral_boost:g}"
                predictions[key] = text_model.classes_[adjusted.argmax(axis=1)]
                results[key] = evaluate(y_val, predictions[key])

        print("Tuning linear SVM and calibrated late fusion", flush=True)
        svm_text_models, svm_image_models = {}, {}
        for c in (0.1, 0.3, 1.0, 3.0):
            mt = svm_classifier(c).fit(tx, y_train)
            pi = svm_classifier(c).fit(im_train, y_train)
            key_t, key_i = f"text_svm_c{c:g}", f"image_svm_c{c:g}"
            predictions[key_t] = mt.predict(vx)
            predictions[key_i] = pi.predict(im_val)
            results[key_t] = evaluate(y_val, predictions[key_t])
            results[key_i] = evaluate(y_val, predictions[key_i])
            svm_text_models[c], svm_image_models[c] = mt, pi
            for weight in (0.2, 0.35, 0.5):
                fused_train = hstack([tx, csr_matrix(im_train * weight)], format="csr")
                fused_val = hstack([vx, csr_matrix(im_val * weight)], format="csr")
                mf = svm_classifier(c).fit(fused_train, y_train)
                key = f"early_svm_c{c:g}_w{weight:g}"
                predictions[key] = mf.predict(fused_val)
                results[key] = evaluate(y_val, predictions[key])
            # Calibrate each modality on identical inner folds, then combine probabilities.
            ct = CalibratedClassifierCV(svm_classifier(c), method="sigmoid", cv=3).fit(tx, y_train)
            ci = CalibratedClassifierCV(svm_classifier(c), method="sigmoid", cv=3).fit(im_train, y_train)
            pt, pi = ct.predict_proba(vx), ci.predict_proba(im_val)
            for weight in (0.2, 0.35, 0.5):
                pr = (1.0 - weight) * pt + weight * pi
                key = f"late_svm_c{c:g}_w{weight:g}"
                predictions[key] = ct.classes_[pr.argmax(axis=1)]
                results[key] = evaluate(y_val, predictions[key])

        print("Evaluating train-only image augmentation", flush=True)
        # Augmented copies are created only for training samples; val images remain untouched.
        aug_features = np.empty((len(train_idx), im_train.shape[1]), dtype=np.float32)
        for j, source_idx in enumerate(train_idx):
            with Image.open(io.BytesIO(zf.read(f"{root}data/{guids[source_idx]}.jpg"))) as im:
                aug_features[j] = augmented_image_vector(im, j)
        aug_train, aug_y = augmented_fusion_training(tx, im_train, aug_features, y_train)
        aug_val = hstack([vx, csr_matrix(im_val * 0.35)], format="csr")
        aug_model = classifier().fit(aug_train, aug_y)
        aug_prob = aug_model.predict_proba(aug_val)
        predictions["early_fusion_augmented"] = aug_model.classes_[aug_prob.argmax(axis=1)]
        results["early_fusion_augmented"] = evaluate(y_val, predictions["early_fusion_augmented"])

        # Select the best validation macro-F1 configuration without looking at test labels.
        candidates = [k for k in results if k.startswith(("early_fusion_", "late_fusion_", "early_svm_", "late_svm_", "late_adjust_"))]
        best_name = max(candidates, key=lambda k: results[k]["macro_f1"])
        print(f"Best validation model: {best_name} {results[best_name]['macro_f1']:.4f}", flush=True)
        summary = {"seed": SEED, "train_size": len(train_idx), "validation_size": len(val_idx),
                   "label_counts_train": dict(Counter(y_train)), "label_counts_validation": dict(Counter(y_val)),
                   "models": results, "selected_model": best_name,
                   "validation_ids": [guids[i] for i in val_idx],
                   "validation_predictions": {k: v.tolist() for k, v in predictions.items()},
                   "validation_labels": y_val.tolist()}
        (out / "validation_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        with (out / "validation_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["guid", "gold", "text_only", "image_only", "fusion"])
            for j, idx in enumerate(val_idx):
                writer.writerow([guids[idx], y_val[j], predictions["text_clean"][j],
                                 predictions["image_only"][j], predictions[best_name][j]])

        # Fit the selected fusion family on all labeled rows and predict the required test order.
        all_clean = [clean_text(t) for t in raw_all[:len(rows)]]
        test_text = [clean_text(t) for t in raw_all[len(rows):]]
        full_tx, full_test_tx = text_features(all_clean, test_text)
        full_im, test_im = image_all[:len(rows)], image_all[len(rows):]
        if best_name.startswith("late_adjust_"):
            bits = best_name.split("_")
            weight = float(bits[2][1:])
            boost = float(bits[3][1:])
            tm, im = classifier().fit(full_tx, labels), classifier().fit(full_im, labels)
            probs = (1.0 - weight) * tm.predict_proba(full_test_tx) + weight * im.predict_proba(test_im)
            probs[:, list(tm.classes_).index("neutral")] *= boost
            test_pred = tm.classes_[probs.argmax(axis=1)]
        elif best_name.startswith("early_svm_"):
            bits = best_name.split("_")
            c = float(bits[2][1:])
            weight = float(bits[3][1:])
            model_train = hstack([full_tx, csr_matrix(full_im * weight)], format="csr")
            model_test = hstack([full_test_tx, csr_matrix(test_im * weight)], format="csr")
            test_pred = svm_classifier(c).fit(model_train, labels).predict(model_test)
        elif best_name.startswith("late_svm_"):
            bits = best_name.split("_")
            c = float(bits[2][1:])
            weight = float(bits[3][1:])
            tm = CalibratedClassifierCV(svm_classifier(c), method="sigmoid", cv=3).fit(full_tx, labels)
            im = CalibratedClassifierCV(svm_classifier(c), method="sigmoid", cv=3).fit(full_im, labels)
            probs = (1.0 - weight) * tm.predict_proba(full_test_tx) + weight * im.predict_proba(test_im)
            test_pred = tm.classes_[probs.argmax(axis=1)]
        elif best_name.startswith("early_fusion"):
            if best_name == "early_fusion_augmented":
                aug_full = np.empty_like(full_im)
                for j, guid in enumerate(guids):
                    with Image.open(io.BytesIO(zf.read(f"{root}data/{guid}.jpg"))) as im:
                        aug_full[j] = augmented_image_vector(im, j)
                model_train, model_y = augmented_fusion_training(full_tx, full_im, aug_full, labels)
                model_test = hstack([full_test_tx, csr_matrix(test_im * 0.35)], format="csr")
            else:
                weight = float(best_name.rsplit("w", 1)[1])
                model_train = hstack([full_tx, csr_matrix(full_im * weight)], format="csr")
                model_test = hstack([full_test_tx, csr_matrix(test_im * weight)], format="csr")
                model_y = labels
            final_model = classifier().fit(model_train, model_y)
            test_pred = final_model.predict(model_test)
        else:
            weight = float(best_name.rsplit("w", 1)[1])
            tm = classifier().fit(full_tx, labels)
            im = classifier().fit(full_im, labels)
            probs = (1.0 - weight) * tm.predict_proba(full_test_tx) + weight * im.predict_proba(test_im)
            test_pred = tm.classes_[probs.argmax(axis=1)]

        output_path = out / "test_predictions.csv"
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["guid", "tag"])
            writer.writeheader()
            writer.writerows({"guid": row["guid"], "tag": pred} for row, pred in zip(test_rows, test_pred))
        with (out / "bad_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["guid", "gold", "predicted", "text"])
            for idx, gold, pred in zip(val_idx, y_val, predictions[best_name]):
                if gold != pred:
                    writer.writerow([guids[idx], gold, pred, raw_all[idx]])
        try:
            import matplotlib.pyplot as plt
            show_keys = ["text_raw", "text_clean", "image_only", "early_fusion_w0.7",
                         "late_fusion_w0.35", "early_fusion_augmented", best_name]
            show_keys = list(dict.fromkeys(k for k in show_keys if k in results))
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(range(len(show_keys)), [results[k]["macro_f1"] for k in show_keys], color="#3b82a0")
            ax.set_xticks(range(len(show_keys)), [k.replace("_", "\n") for k in show_keys], fontsize=8)
            ax.set_ylabel("Validation macro-F1")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(out / "model_comparison.png", dpi=180)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(5, 4.5))
            matrix = np.asarray(results[best_name]["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues")
            ax.set_xticks(range(3), LABELS, rotation=25)
            ax.set_yticks(range(3), LABELS)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Gold")
            for y in range(3):
                for x in range(3):
                    ax.text(x, y, str(matrix[y, x]), ha="center", va="center")
            fig.tight_layout()
            fig.savefig(out / "confusion_matrix.png", dpi=180)
            plt.close(fig)
        except ImportError:
            print("matplotlib is unavailable; skipped plots", flush=True)
        print(f"Wrote {len(test_pred)} test predictions to {output_path}", flush=True)


if __name__ == "__main__":
    main()
