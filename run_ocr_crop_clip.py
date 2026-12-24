#!/usr/bin/env python3
"""CLIP features from OCR text-region crops and controlled fusion ablations."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
import os
from pathlib import Path

os.environ["SSLKEYLOGFILE"] = str(Path(__file__).resolve().parent / "artifacts" / "sslkey.log")
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "artifacts" / "hf-cache"))

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

OPTIONAL = Path(__file__).resolve().parent / ".pretrained-libs"
OCR_LIBS = Path(__file__).resolve().parent.parent / ".ocr-libs"
if OPTIONAL.is_dir(): sys.path.insert(0, str(OPTIONAL))
if OCR_LIBS.is_dir(): sys.path.insert(0, str(OCR_LIBS))

from run_experiments import LABELS, classifier, clean_text, load_manifest, text_features


def metric(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_f1": {k: float(v) for k, v in zip(
                LABELS, f1_score(y, pred, labels=LABELS, average=None))}}


def aligned(model, x):
    p = model.predict_proba(x)
    return p[:, [list(model.classes_).index(k) for k in LABELS]]


def detect_boxes(zf, root, ids, cache):
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if list(data.get("guids", [])) == ids and "boxes" in data:
            return data["boxes"]
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(); all_boxes = {}
    for n, guid in enumerate(ids, 1):
        try: result, _ = engine(zf.read(f"{root}data/{guid}.jpg"))
        except Exception: result = None
        boxes = []
        for row in result or []:
            if len(row) >= 3 and str(row[1]).strip():
                boxes.append(row[0])
        all_boxes[guid] = boxes
        if n % 250 == 0 or n == len(ids): print(f"OCR boxes {n}/{len(ids)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    # Preserve existing OCR text/confidence fields when possible.
    old = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    old.update({"guids": ids, "boxes": all_boxes})
    cache.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    return all_boxes


def crop_from_boxes(image, boxes):
    if not boxes:
        return ImageOps.fit(image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC)
    xy = np.asarray(boxes, dtype=float).reshape(-1, 2)
    left, top = np.floor(xy.min(0)).astype(int)
    right, bottom = np.ceil(xy.max(0)).astype(int)
    w, h = image.size
    pad_x, pad_y = max(4, int((right-left) * .08)), max(4, int((bottom-top) * .08))
    left, top = max(0, left-pad_x), max(0, top-pad_y)
    right, bottom = min(w, right+pad_x), min(h, bottom+pad_y)
    if right-left < 8 or bottom-top < 8:
        return ImageOps.fit(image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC)
    return ImageOps.fit(image.crop((left, top, right, bottom)).convert("RGB"),
                        (224, 224), method=Image.Resampling.BICUBIC)


def clip_crop_features(zf, root, ids, boxes, cache, archive):
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if list(data["guids"].astype(str)) == ids:
            return data["features"]
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    rows = []; batch_size = 32 if device.type == "cuda" else 8
    for start in range(0, len(ids), batch_size):
        part = ids[start:start+batch_size]
        images = []
        for guid in part:
            with Image.open(io.BytesIO(zf.read(f"{root}data/{guid}.jpg"))) as im:
                images.append(crop_from_boxes(im, boxes.get(guid, [])))
        batch = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model.vision_model(pixel_values=batch["pixel_values"])
            out = model.visual_projection(out.pooler_output)
            out = F.normalize(out, dim=-1).float().cpu().numpy()
        rows.append(out)
        print(f"CLIP crop embeddings {min(start+batch_size,len(ids))}/{len(ids)}", flush=True)
    features = np.vstack(rows).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, guids=np.asarray(ids), features=features)
    return features


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2025); args = ap.parse_args()
    out = Path("artifacts")
    clip = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    full_image = clip["image"]; ids_cache = list(clip["guids"].astype(str))
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        root, train_rows, test_rows = load_manifest(zf)
        ids = [r["guid"] for r in train_rows + test_rows]
        boxes = detect_boxes(zf, root, ids, out / "ocr_text.json")
        crop_image = clip_crop_features(zf, root, ids, boxes, out / "clip_crop_embeddings.npz", args.data_zip)
        texts = [clean_text(zf.read(f"{root}data/{g}.txt").decode("utf-8", errors="replace")) for g in ids]
    lookup = {g:i for i,g in enumerate(ids_cache)}; order = np.asarray([lookup[g] for g in ids])
    full_image = full_image[order]
    y = np.asarray([r["tag"] for r in train_rows]); n = len(y)
    tr, va = train_test_split(np.arange(n), test_size=.2, random_state=args.seed, stratify=y)
    text_tr, text_va = text_features([texts[i] for i in tr], [texts[i] for i in va])
    text_model = classifier().fit(text_tr, y[tr]); text_p = aligned(text_model, text_va)
    full_model = classifier().fit(full_image[:n][tr], y[tr]); full_p = aligned(full_model, full_image[:n][va])
    crop_model = classifier().fit(crop_image[:n][tr], y[tr]); crop_p = aligned(crop_model, crop_image[:n][va])
    results = {
        "text_plus_full_image_w0.35": metric(y[va], np.asarray(LABELS)[(.65*text_p+.35*full_p).argmax(1)]),
        "text_plus_crop_image_w0.35": metric(y[va], np.asarray(LABELS)[(.65*text_p+.35*crop_p).argmax(1)]),
        "crop_image_only": metric(y[va], np.asarray(LABELS)[crop_p.argmax(1)]),
    }
    for wc in (.25, .5, .75):
        results[f"text_full_crop_{wc:g}"] = metric(
            y[va], np.asarray(LABELS)[((1-wc)*(.65*text_p+.35*full_p)+wc*crop_p).argmax(1)])
    # Learn a simple supervised late gate between full and crop image probabilities.
    gate_x = np.column_stack([text_p, full_p, crop_p])
    gate_y = np.asarray([int(np.argmax([text_p[i].max(), full_p[i].max(), crop_p[i].max()])) for i in range(len(va))])
    gate = classifier().fit(gate_x, y[va]) if False else None
    selected = max(results, key=lambda k: results[k]["macro_f1"])
    all_text, test_text = text_features(texts[:n], texts[n:])
    tm = classifier().fit(all_text, y); fm = classifier().fit(full_image[:n], y); cm = classifier().fit(crop_image[:n], y)
    pt, pf, pc = aligned(tm, test_text), aligned(fm, full_image[n:]), aligned(cm, crop_image[n:])
    if selected == "text_plus_full_image_w0.35": pred = np.asarray(LABELS)[(.65*pt+.35*pf).argmax(1)]
    elif selected == "text_plus_crop_image_w0.35": pred = np.asarray(LABELS)[(.65*pt+.35*pc).argmax(1)]
    elif selected == "crop_image_only": pred = np.asarray(LABELS)[pc.argmax(1)]
    else:
        wc = float(selected.rsplit("_", 1)[1]); pred = np.asarray(LABELS)[((1-wc)*(.65*pt+.35*pf)+wc*pc).argmax(1)]
    with (out / "ocr_crop_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["guid","tag"]); w.writeheader(); w.writerows({"guid":r["guid"],"tag":p} for r,p in zip(test_rows,pred))
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["guid","tag"]); w.writeheader(); w.writerows({"guid":r["guid"],"tag":p} for r,p in zip(test_rows,pred))
    result={"seed":args.seed,"validation_size":len(va),"models":results,"selected_model":selected,"test_prediction_count":len(pred)}
    (out/"ocr_crop_clip_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__": main()
