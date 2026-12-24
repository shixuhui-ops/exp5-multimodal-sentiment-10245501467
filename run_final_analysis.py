"""Fixed-configuration ablations and inspectable errors of the submitted ensemble."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import re
import zipfile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from run_experiments import LABELS, classifier, clean_text, load_manifest, text_features
from run_probability_ensemble import aligned, metric


MODEL_NAMES = {
    "full_final": "最终模型",
    "without_ocr": "去除 OCR 内容",
    "without_clip_text": "去除 CLIP 文本分支",
    "without_clip_image": "去除 CLIP 图像分支（保留 OCR）",
    "text_only": "只输入帖子文本",
    "image_only": "只输入图像（OCR+CLIP 图像）",
    "clip_image_only": "仅 CLIP 图像",
    "without_calibration": "去除 neutral 校准",
}

CASE_NOTES = {
    "2981": ("商品标题中的情绪词",
             "原文是艺术印刷品的商品标题，图片为风暴中受惊的马。Frightened/Storm 所描述的是作品内容，"
             "不一定是发帖人的负面态度。只输入帖子文本仍判为 negative，仅 CLIP 图像则为 positive，"
             "提示文本分支可能受作品名中的情绪词影响，需要区分被描述对象和表达者情绪。"),
    "4657": ("短文本与跨语言截图",
             "原文仅有损坏字符和链接，图片是日语天气应用截图。OCR 混合地名、数字、时间和英文 Weather Channel，"
             "有效情绪信息很少。完整模型判为 negative，而固定配置去除 OCR 后恢复为 neutral，"
             "表明本例加入 OCR 并不有利，也说明总体提升不等于每条样本都获益。"),
    "1404": ("海报外观与批判语义冲突",
             "图片是 PAN 电影海报，帖子包含 dismal、EverRacistLand，海报文字也提到 RACISM。"
             "最终预测却为 positive，只输入帖子文本也未纠正，因此不能只归因于图像权重。"
             "该例体现对批判性语言、标签词和讽刺语境的理解不足；OCR 连写可能增加难度，"
             "但单个案例不能证明每个因素的因果作用。"),
}


def mix_branches(probabilities, weights, neutral_boost=1.0):
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one branch must have positive weight")
    mixed = sum(weights[k] * probabilities[k] for k in weights) / total
    mixed = mixed.copy()
    mixed[:, LABELS.index("neutral")] *= neutral_boost
    return mixed


def latex_escape(value):
    escapes = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
               "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    value = value.replace("\ufffd", "[UNK]").replace("\n", " ")
    return "".join(escapes.get(c, c) for c in value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    out = Path("artifacts")
    selected = json.loads((out / "probability_ensemble_results.json").read_text(encoding="utf-8"))
    if selected["seed"] != args.seed:
        raise ValueError("Ablations must use the same seed as the selected ensemble")
    cached = np.load(out / "clip_embeddings.npz", allow_pickle=False)
    cache_order = {g: i for i, g in enumerate(cached["guids"].astype(str))}
    ocr = json.loads((out / "ocr_text.json").read_text(encoding="utf-8"))
    ocr_by_id = dict(zip(ocr["guids"], ocr["texts"]))
    with zipfile.ZipFile(args.data_zip) as zf:
        root, rows, _ = load_manifest(zf)
        ids = [r["guid"] for r in rows]
        raw = [zf.read(f"{root}data/{g}.txt").decode("utf-8", errors="replace").strip() for g in ids]
        images = {g: Image.open(io.BytesIO(zf.read(f"{root}data/{g}.jpg"))).convert("RGB")
                  for g in CASE_NOTES}
    texts = [clean_text(t) for t in raw]
    ocr_text = [clean_text(ocr_by_id.get(g, "")) for g in ids]
    y = np.asarray([r["tag"] for r in rows])
    order = np.asarray([cache_order[g] for g in ids])
    ct, ci = cached["text"][order], cached["image"][order]
    train, val = train_test_split(np.arange(len(rows)), test_size=.2, random_state=args.seed, stratify=y)

    def text_probability(documents):
        xtr, xva = text_features([documents[i] for i in train], [documents[i] for i in val])
        return aligned(classifier().fit(xtr, y[train]), xva)

    # Retain the separator for every sample, matching the final ensemble exactly.
    p_joint = text_probability([t + " <ocr> " + o for t, o in zip(texts, ocr_text)])
    p_no_ocr = text_probability([t + " <ocr> " for t in texts])
    p_ocr = text_probability([" <ocr> " + o for o in ocr_text])
    p_ct = aligned(classifier().fit(ct[train], y[train]), ct[val])
    p_ci = aligned(classifier().fit(ci[train], y[train]), ci[val])
    w = selected["selected_weights"]
    expanded = {"joint": float(w["text_ocr"] + .5*w["ocr_clip"]),
                "clip_text": float(.65*w["clip_late"]),
                "clip_image": float(.35*w["clip_late"] + .5*w["ocr_clip"] + w["clip_image"])}
    base = {"joint": p_joint, "clip_text": p_ct, "clip_image": p_ci}
    boost = w["neutral_boost"]
    probabilities = {"full_final": mix_branches(base, expanded, boost)}
    probabilities["without_ocr"] = mix_branches({**base, "joint": p_no_ocr}, expanded, boost)
    for branch in ("clip_text", "clip_image"):
        probabilities["without_" + branch] = mix_branches(base, {k: v for k, v in expanded.items() if k != branch}, boost)
    probabilities["text_only"] = mix_branches({**base, "joint": p_no_ocr},
                                              {k: v for k, v in expanded.items() if k != "clip_image"}, boost)
    probabilities["image_only"] = mix_branches({**base, "joint": p_ocr},
                                               {k: v for k, v in expanded.items() if k != "clip_text"}, boost)
    probabilities["clip_image_only"] = mix_branches({"clip_image": p_ci}, {"clip_image": 1.0}, boost)
    probabilities["without_calibration"] = mix_branches(base, expanded)
    predictions = {k: np.asarray(LABELS)[p.argmax(1)].tolist() for k, p in probabilities.items()}
    gold = y[val].tolist()
    metrics = {k: metric(gold, pred) for k, pred in predictions.items()}
    validation_ids = [ids[i] for i in val]
    with (out / "probability_ensemble_validation.csv").open(encoding="utf-8-sig") as handle:
        reference = list(csv.DictReader(handle))
    if validation_ids != [r["guid"] for r in reference] or predictions["full_final"] != [r["prediction"] for r in reference]:
        raise ValueError("The full ablation model does not reproduce the final model")
    result = {"seed": args.seed, "validation_size": len(val), "expanded_weights": expanded,
              "neutral_boost": boost,
              "protocol": "Same held-out split, C=2 balanced LR, fold-local TF-IDF; fixed selected weights and neutral boost; remaining weights renormalized; no ablation retuning",
              "image_only_definition": "Only pixels enter: OCR text extracted from pixels plus CLIP image; no post text or CLIP post-text embedding",
              "text_only_definition": "Only post text enters TF-IDF and CLIP text; no OCR or pixel features",
              "scope": "Descriptive ablations on a previously used validation split; not an independent unbiased generalization estimate",
              "guids": validation_ids, "gold": gold, "models": metrics, "predictions": predictions}
    (out / "final_ablation_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "final_ablation_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["guid", "gold", *predictions])
        for i, guid in enumerate(validation_ids):
            writer.writerow([guid, gold[i], *[pred[i] for pred in predictions.values()]])

    table = [r"\begin{table}[H]", r"\centering", r"\caption{最终模型的固定配置消融（不重新调权重或校准系数）}",
             r"\begin{tabular}{lrrr}", r"\toprule", r"输入或结构 & Accuracy & Macro-F1 & Neutral-F1\\", r"\midrule"]
    for name, label in MODEL_NAMES.items():
        m = metrics[name]
        table.append(f"{label} & {m['accuracy']:.4f} & {m['macro_f1']:.4f} & {m['per_class_f1']['neutral']:.3f}" + r"\\")
    table += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "final_ablation_table.tex").write_text("\n".join(table), encoding="utf-8")

    cases = []
    fig, axes = plt.subplots(1, len(CASE_NOTES), figsize=(9, 2.8))
    for ax, (guid, (title, interpretation)) in zip(axes, CASE_NOTES.items()):
        i = validation_ids.index(guid); original = ids.index(guid)
        pred = predictions["full_final"][i]
        if pred == gold[i]:
            raise ValueError(f"Selected error case {guid} is no longer an error; review the case selection")
        q = probabilities["full_final"][i]; q = q / q.sum()
        cases.append({"guid": guid, "gold": gold[i], "prediction": pred,
                      "title": title, "post_excerpt": raw[original][:240],
                      "ocr_excerpt": ocr_by_id.get(guid, "")[:240], "analysis": interpretation,
                      "probabilities": {k: float(v) for k, v in zip(LABELS, q)},
                      "ablation_predictions": {name: p[i] for name, p in predictions.items()}})
        ax.imshow(images[guid]); ax.axis("off")
        ax.set_title(f"GUID {guid}\nGold: {gold[i]} / Pred: {pred}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "final_error_cases.png", dpi=180)
    plt.close(fig)
    (out / "final_error_cases.json").write_text(json.dumps({"selection": "Three manually inspected validation errors; illustrative, not representative frequency estimates", "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")
    case_tex = [r"\begin{figure}[H]", r"\centering",
                r"\includegraphics[width=0.88\linewidth]{artifacts/final_error_cases.png}",
                r"\caption{三条验证集误判的缩略图；原始图片文件不随提交包分发}", r"\end{figure}"]
    for case in cases:
        excerpt = re.sub(r"https?://\S+", "[URL]", case["post_excerpt"])
        case_tex.append(r"\noindent\textbf{GUID " + case["guid"] + "：" + case["title"] + r"。} "
                        + "真实标签 " + case["gold"] + "，预测 " + case["prediction"] + "。原文摘录：\\texttt{"
                        + latex_escape(excerpt) + "}。" + case["analysis"] + r"\par")
    case_tex.append("这三条样本由人工挑选，仅用于展示失败机制；不代表所有错误的频率，也不足以证明标签本身错误。摘录中链接简写为 [URL]，损坏字符显示为 [UNK]。")
    (out / "final_case_analysis.tex").write_text("\n\n".join(case_tex), encoding="utf-8")
    print(json.dumps({"expanded_weights": expanded, "models": metrics, "error_case_guids": list(CASE_NOTES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
