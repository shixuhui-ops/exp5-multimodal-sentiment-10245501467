#!/usr/bin/env python3
"""Run CLIP embeddings and BLIP image-caption experiments on the same split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

OPTIONAL_LIBS = Path(__file__).resolve().parent / ".pretrained-libs"
if OPTIONAL_LIBS.is_dir():
    sys.path.insert(0, str(OPTIONAL_LIBS))
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "artifacts" / "hf-cache"))
os.environ["SSLKEYLOGFILE"] = str(Path(__file__).resolve().parent / "artifacts" / "sslkey.log")

import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from run_experiments import (LABELS, SEED, classifier, clean_text, evaluate,
                             get_text, load_manifest, text_features)

VALIDATION_PREDICTIONS = {}


def signature(archive: Path, model_name: str) -> str:
    source = f"{archive.resolve()}:{archive.stat().st_size}:{archive.stat().st_mtime_ns}:{model_name}"
    return hashlib.sha256(source.encode()).hexdigest()


def load_or_extract_clip(zf, root, ids, texts, archive, cache):
    model_name = "openai/clip-vit-base-patch32"
    sig = signature(archive, model_name)
    if cache.exists():
        try:
            old = np.load(cache, allow_pickle=False)
            if str(old["signature"]) == sig and list(old["guids"].astype(str)) == ids:
                print("Loaded CLIP feature cache", flush=True)
                return old["text"], old["image"]
        except (OSError, ValueError, KeyError):
            pass
    from transformers import CLIPModel, CLIPProcessor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Loading {model_name} on {device}", flush=True)
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    text_rows, image_rows = [], []
    batch_size = 32 if device.type == "cuda" else 8
    for start in range(0, len(ids), batch_size):
        stop = min(start + batch_size, len(ids))
        images = [Image.open(io.BytesIO(zf.read(f"{root}data/{g}.jpg"))).convert("RGB") for g in ids[start:stop]]
        batch = processor(text=texts[start:stop], images=images, padding="max_length", truncation=True,
                          max_length=77, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.inference_mode():
            output = model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"),
                           pixel_values=batch["pixel_values"])
            text_emb = F.normalize(output.text_embeds, dim=-1)
            image_emb = F.normalize(output.image_embeds, dim=-1)
        text_rows.append(text_emb.float().cpu().numpy())
        image_rows.append(image_emb.float().cpu().numpy())
        if (stop % 512 == 0) or stop == len(ids):
            print(f"CLIP embeddings {stop}/{len(ids)}", flush=True)
    text_features_all, image_features_all = np.vstack(text_rows), np.vstack(image_rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, signature=sig, guids=np.asarray(ids), text=text_features_all, image=image_features_all)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return text_features_all, image_features_all


def load_or_generate_blip_captions(zf, root, ids, archive, cache):
    model_name = "Salesforce/blip-image-captioning-base"
    sig = signature(archive, model_name)
    if cache.exists():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data["signature"] == sig and list(data["captions"]) == ids:
                print("Loaded BLIP caption cache", flush=True)
                return [data["captions"][g] for g in ids]
        except (OSError, ValueError, KeyError):
            pass
    from transformers import BlipForConditionalGeneration, BlipProcessor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Loading {model_name} on {device}", flush=True)
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    captions = {}
    batch_size = 8 if device.type == "cuda" else 2
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start:start + batch_size]
        images = [Image.open(io.BytesIO(zf.read(f"{root}data/{g}.jpg"))).convert("RGB") for g in batch_ids]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
        with torch.inference_mode():
            generated = model.generate(pixel_values=pixels, max_new_tokens=28, num_beams=1)
        texts = processor.batch_decode(generated, skip_special_tokens=True)
        captions.update({g: caption.strip() for g, caption in zip(batch_ids, texts)})
        if (start + len(batch_ids)) % 256 < batch_size or start + len(batch_ids) == len(ids):
            print(f"BLIP captions {start + len(batch_ids)}/{len(ids)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"signature": sig, "captions": captions}, ensure_ascii=False), encoding="utf-8")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return [captions[g] for g in ids]


def add_result(results, name, y, prediction):
    VALIDATION_PREDICTIONS[name] = np.asarray(prediction)
    details = evaluate(y, prediction)
    results[name] = {"accuracy": details["accuracy"], "macro_f1": details["macro_f1"],
                     "weighted_f1": details["weighted_f1"], "per_class_f1": details["per_class_f1"],
                     "confusion_matrix": details["confusion_matrix"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-zip", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--models", choices=["clip", "blip", "all"], default="all")
    args = parser.parse_args()
    archive = args.data_zip.resolve()
    out = Path("artifacts")
    with zipfile.ZipFile(archive) as zf:
        root, train, test = load_manifest(zf)
        labels = np.asarray([row["tag"] for row in train])
        guids = [row["guid"] for row in train]
        test_ids = [row["guid"] for row in test]
        ids = guids + test_ids
        raw_texts = [get_text(zf, root, g) for g in ids]
        texts = [clean_text(t) for t in raw_texts]
        train_idx, val_idx = train_test_split(np.arange(len(train)), test_size=args.validation_size,
                                              random_state=args.seed, stratify=labels)
        y_train, y_val = labels[train_idx], labels[val_idx]
        results = {}

        if args.models in ("clip", "all"):
            clip_text, clip_image = load_or_extract_clip(zf, root, ids, texts, archive,
                                                          out / "clip_embeddings.npz")
            t_train, t_val = clip_text[train_idx], clip_text[val_idx]
            i_train, i_val = clip_image[train_idx], clip_image[val_idx]
            for name, x_train, x_val in (("clip_text", t_train, t_val), ("clip_image", i_train, i_val),
                                          ("clip_early_fusion", np.hstack([t_train, i_train]),
                                           np.hstack([t_val, i_val]))):
                model = classifier().fit(x_train, y_train)
                add_result(results, name, y_val, model.predict(x_val))
            tm, im = classifier().fit(t_train, y_train), classifier().fit(i_train, y_train)
            pt, pi = tm.predict_proba(t_val), im.predict_proba(i_val)
            for weight in (0.2, 0.35, 0.5):
                probs = (1.0 - weight) * pt + weight * pi
                add_result(results, f"clip_late_w{weight:g}", y_val, tm.classes_[probs.argmax(1)])
            for neutral_boost in (1.1, 1.25, 1.5, 1.75):
                probs = 0.65 * pt + 0.35 * pi
                probs[:, list(tm.classes_).index("neutral")] *= neutral_boost
                add_result(results, f"clip_late_adjust_n{neutral_boost:g}", y_val,
                           tm.classes_[probs.argmax(1)])
            # CLIP image-text similarity to explicit sentiment prompts is a zero-shot baseline.
            from transformers import CLIPModel, CLIPProcessor
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            prompts = ["a photo expressing negative sentiment", "a photo with neutral sentiment",
                       "a photo expressing positive sentiment"]
            tokens = processor(text=prompts, padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                prompt_output = model.text_model(input_ids=tokens["input_ids"],
                                                 attention_mask=tokens.get("attention_mask"))
                prompt_embeddings = F.normalize(model.text_projection(prompt_output.pooler_output), dim=-1)
            zero_shot = clip_image[val_idx] @ prompt_embeddings.float().cpu().numpy().T
            add_result(results, "clip_zero_shot_image", y_val, np.asarray(LABELS)[zero_shot.argmax(1)])
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.models in ("blip", "all"):
            captions = load_or_generate_blip_captions(zf, root, ids, archive,
                                                       out / "blip_captions.json")
            caption_train = [captions[i] for i in train_idx]
            caption_val = [captions[i] for i in val_idx]
            bx_train, bx_val = text_features(caption_train, caption_val, min_df=1)
            bm = classifier().fit(bx_train, y_train)
            add_result(results, "blip_caption_only", y_val, bm.predict(bx_val))
            joint_train = [texts[i] + " <image_caption> " + captions[i] for i in train_idx]
            joint_val = [texts[i] + " <image_caption> " + captions[i] for i in val_idx]
            jx_train, jx_val = text_features(joint_train, joint_val, min_df=2)
            jm = classifier().fit(jx_train, y_train)
            add_result(results, "blip_caption_plus_text", y_val, jm.predict(jx_val))
            social_train = [texts[i] for i in train_idx]
            social_val = [texts[i] for i in val_idx]
            sx_train, sx_val = text_features(social_train, social_val)
            sm = classifier().fit(sx_train, y_train)
            ps, pj = sm.predict_proba(sx_val), jm.predict_proba(jx_val)
            for weight in (0.25, 0.5, 0.75):
                probs = (1.0 - weight) * ps + weight * pj
                add_result(results, f"blip_late_w{weight:g}", y_val, sm.classes_[probs.argmax(1)])

        out.mkdir(exist_ok=True)
        selected = max(results, key=lambda name: results[name]["macro_f1"])
        with (out / "pretrained_validation_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["guid", "gold", "predicted", "text"])
            for idx, gold, pred in zip(val_idx, y_val, VALIDATION_PREDICTIONS[selected]):
                writer.writerow([guids[idx], gold, pred, raw_texts[idx]])
        if selected.startswith("clip_"):
            full_train, full_test = len(train), len(test)
            ct, ci = clip_text[:full_train], clip_image[:full_train]
            ctest_t, ctest_i = clip_text[full_train:full_train + full_test], clip_image[full_train:full_train + full_test]
            if selected == "clip_text":
                final = classifier().fit(ct, labels)
                test_prediction = final.predict(ctest_t)
            elif selected == "clip_image":
                final = classifier().fit(ci, labels)
                test_prediction = final.predict(ctest_i)
            elif selected == "clip_early_fusion":
                final = classifier().fit(np.hstack([ct, ci]), labels)
                test_prediction = final.predict(np.hstack([ctest_t, ctest_i]))
            elif selected == "clip_zero_shot_image":
                from transformers import CLIPModel, CLIPProcessor
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
                processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                prompts = ["a photo expressing negative sentiment", "a photo with neutral sentiment",
                           "a photo expressing positive sentiment"]
                tokens = processor(text=prompts, padding=True, return_tensors="pt").to(device)
                with torch.inference_mode():
                    encoded = model.text_model(input_ids=tokens["input_ids"],
                                               attention_mask=tokens.get("attention_mask"))
                    prompt_emb = F.normalize(model.text_projection(encoded.pooler_output), dim=-1)
                test_prediction = np.asarray(LABELS)[(ctest_i @ prompt_emb.float().cpu().numpy().T).argmax(1)]
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                final_t, final_i = classifier().fit(ct, labels), classifier().fit(ci, labels)
                if selected.startswith("clip_late_adjust_"):
                    boost = float(selected.rsplit("n", 1)[1])
                    probs = 0.65 * final_t.predict_proba(ctest_t) + 0.35 * final_i.predict_proba(ctest_i)
                    probs[:, list(final_t.classes_).index("neutral")] *= boost
                else:
                    weight = float(selected.rsplit("w", 1)[1])
                    probs = (1.0 - weight) * final_t.predict_proba(ctest_t) + weight * final_i.predict_proba(ctest_i)
                test_prediction = final_t.classes_[probs.argmax(1)]
        else:
            full_train, full_test = len(train), len(test)
            caption_train_all = captions[:full_train]
            caption_test = captions[full_train:full_train + full_test]
            joint_all = [texts[i] + " <image_caption> " + captions[i] for i in range(full_train)]
            joint_test = [texts[full_train + i] + " <image_caption> " + caption_test[i] for i in range(full_test)]
            if selected == "blip_caption_only":
                bx, btest = text_features(caption_train_all, caption_test, min_df=1)
                test_prediction = classifier().fit(bx, labels).predict(btest)
            else:
                jx, jtest = text_features(joint_all, joint_test, min_df=2)
                joint_model = classifier().fit(jx, labels)
                if selected == "blip_caption_plus_text":
                    test_prediction = joint_model.predict(jtest)
                else:
                    sx, stest = text_features(texts[:full_train], texts[full_train:full_train + full_test])
                    social_model = classifier().fit(sx, labels)
                    weight = float(selected.rsplit("w", 1)[1])
                    probs = (1.0 - weight) * social_model.predict_proba(stest) + weight * joint_model.predict_proba(jtest)
                    test_prediction = social_model.classes_[probs.argmax(1)]
        prediction_rows = [{"guid": row["guid"], "tag": pred} for row, pred in zip(test, test_prediction)]
        for prediction_path in (out / "pretrained_test_predictions.csv", out / "test_predictions.csv"):
            with prediction_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["guid", "tag"])
                writer.writeheader()
                writer.writerows(prediction_rows)
        summary = {"seed": args.seed, "validation_size": len(val_idx), "models": results,
                   "selected_model": selected, "test_prediction_count": len(test_prediction)}
        (out / "pretrained_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        try:
            import matplotlib.pyplot as plt
            base_path = out / "validation_results.json"
            base_models = json.loads(base_path.read_text(encoding="utf-8"))["models"] if base_path.exists() else {}
            display = [
                ("TF-IDF text", base_models.get("text_clean", {}).get("macro_f1")),
                ("HOG image", base_models.get("image_only", {}).get("macro_f1")),
                ("HOG early", base_models.get("early_fusion_w0.7", {}).get("macro_f1")),
                ("HOG late+cal", base_models.get("late_adjust_w0.35_n1.1", {}).get("macro_f1")),
                ("HOG augmented", base_models.get("early_fusion_augmented", {}).get("macro_f1")),
                ("CLIP text", results.get("clip_text", {}).get("macro_f1")),
                ("CLIP image", results.get("clip_image", {}).get("macro_f1")),
                ("CLIP early", results.get("clip_early_fusion", {}).get("macro_f1")),
                ("CLIP late", results.get("clip_late_w0.35", {}).get("macro_f1")),
                ("CLIP selected", results.get("clip_late_adjust_n1.1", {}).get("macro_f1")),
                ("CLIP zero-shot", results.get("clip_zero_shot_image", {}).get("macro_f1")),
                ("BLIP caption", results.get("blip_caption_only", {}).get("macro_f1")),
                ("BLIP + text", results.get("blip_caption_plus_text", {}).get("macro_f1")),
                ("BLIP late", results.get("blip_late_w0.75", {}).get("macro_f1")),
            ]
            display = [(name, value) for name, value in display if value is not None]
            fig, ax = plt.subplots(figsize=(10, 4.8))
            ax.bar(range(len(display)), [value for _, value in display], color="#3b82a0")
            ax.set_xticks(range(len(display)), [name.replace(" ", "\n") for name, _ in display], fontsize=8)
            ax.set_ylabel("Validation macro-F1")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(out / "pretrained_comparison.png", dpi=180)
            plt.close(fig)
        except ImportError:
            pass
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
