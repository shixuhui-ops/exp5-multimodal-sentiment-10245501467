#!/usr/bin/env python3
"""Generate final report figures from saved experiment artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False})


def model_comparison():
    base = json.loads((OUT / "validation_results.json").read_text(encoding="utf-8"))["models"]
    pretrained = json.loads((OUT / "pretrained_results.json").read_text(encoding="utf-8"))["models"]
    ocr = json.loads((OUT / "ocr_results.json").read_text(encoding="utf-8"))["models"]
    ensemble = json.loads((OUT / "probability_ensemble_results.json").read_text(encoding="utf-8"))["models"]
    crop = json.loads((OUT / "ocr_crop_clip_results.json").read_text(encoding="utf-8"))["models"]
    values = [
        ("TF-IDF\ntext", base["text_clean"]["macro_f1"]),
        ("HOG\nimage", base["image_only"]["macro_f1"]),
        ("CLIP\nlate", pretrained["clip_late_w0.35"]["macro_f1"]),
        ("Text+OCR\n+CLIP", ocr["text_ocr_plus_clip_image_w0.5"]["macro_f1"]),
        ("Probability\nensemble", ensemble["probability_ensemble"]["macro_f1"]),
        ("BLIP\nlate", pretrained["blip_late_w0.75"]["macro_f1"]),
        ("Crop CLIP\nensemble", crop["text_full_crop_0.25"]["macro_f1"]),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    bars = ax.bar(range(len(values)), [v for _, v in values], color=["#7aa6c2"]*4 + ["#d97757"] + ["#7aa6c2"]*2)
    ax.set_xticks(range(len(values)), [k for k, _ in values])
    ax.set_ylabel("Validation macro-F1")
    ax.set_ylim(0, .8)
    ax.grid(axis="y", alpha=.25)
    for bar, (_, val) in zip(bars, values): ax.text(bar.get_x()+bar.get_width()/2, val+.012, f"{val:.3f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "model_macro_f1_comparison.png", dpi=200); plt.close(fig)


def oof_distribution():
    data = json.loads((OUT / "ensemble_oof_cv_results.json").read_text(encoding="utf-8"))
    reps = data["repeats_detail"]
    base = [r["models"]["ocr_clip"]["macro_f1"] for r in reps]
    ens = [r["models"]["ensemble"]["macro_f1"] for r in reps]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(reps)); ax.plot(x, base, "o-", label="Text+OCR+CLIP", color="#7aa6c2", lw=2)
    ax.plot(x, ens, "o-", label="Probability ensemble", color="#d97757", lw=2)
    ax.set_xticks(x, [f"Repeat {r['repeat']}" for r in reps])
    ax.set_ylabel("OOF macro-F1"); ax.set_ylim(.60, .68); ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "oof_repeat_distribution.png", dpi=200); plt.close(fig)


def ocr_groups():
    data = json.loads((OUT / "probability_ensemble_results.json").read_text(encoding="utf-8"))
    groups = data["models"]["ocr_subgroups"]
    names = ["OCR text detected", "No OCR text"]
    acc = [groups["with_text"]["accuracy"], groups["without_text"]["accuracy"]]
    f1 = [groups["with_text"]["macro_f1"], groups["without_text"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(6.8, 4.2)); x=np.arange(2); width=.34
    b1=ax.bar(x-width/2,acc,width,label="Accuracy",color="#7aa6c2"); b2=ax.bar(x+width/2,f1,width,label="Macro-F1",color="#d97757")
    ax.set_xticks(x,names); ax.set_ylim(0, .9); ax.set_ylabel("Validation score"); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False)
    for bars in (b1,b2):
        for bar in bars: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.015,f"{bar.get_height():.3f}",ha="center",fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "ocr_subgroup_comparison.png", dpi=200); plt.close(fig)


def quality_gate_summary():
    data = json.loads((OUT / "ocr_quality_gate_results.json").read_text(encoding="utf-8"))
    gate = data["models"][data["selected_model"]]["macro_f1"]
    fixed = data["models"]["fixed_text_ocr_image"]["macro_f1"]
    paragraph = (
        "质量感知门控加入 OCR 置信度、非空标记、长度、原文与 OCR 词项重合度及 CLIP 图文相似度。"
        "文本与 OCR 的词表和 IDF 均只在当前训练分区拟合；内层 OOF 也分别重拟合，避免验证特征泄漏。"
        f"修正后，门控（含验证集选择的校准）macro-F1 为 {gate:.4f}，"
        f"相同三专家固定融合为 {fixed:.4f}。"
        f"三次重复五折中，未校准门控的合并 OOF macro-F1 为 {data['repeated_cv_macro_f1_mean']:.4f}"
        f" $\\pm$ {data['repeated_cv_macro_f1_std']:.4f}，"
        f"同专家固定融合为 {data['fixed_repeated_cv_macro_f1_mean']:.4f}"
        f" $\\pm$ {data['fixed_repeated_cv_macro_f1_std']:.4f}。"
        "均值和样本标准差按三次重复统计，不混用十五折的离散度。"
        "该对照用于评估当前质量特征，不将单次验证集表现外推为普遍优势。"
    )
    (OUT / "quality_gate_summary.tex").write_text(paragraph, encoding="utf-8")


def baseline_values():
    models = json.loads((OUT / "validation_results.json").read_text(encoding="utf-8"))["models"]
    augmented = models["early_fusion_augmented"]
    baseline = models["early_fusion_w0.35"]
    values = {"AugAccuracy": f"{augmented['accuracy']:.4f}",
              "AugMacroFone": f"{augmented['macro_f1']:.4f}",
              "AugNeutralFone": f"{augmented['per_class_f1']['neutral']:.3f}",
              "AugBaseAccuracy": f"{baseline['accuracy']:.4f}",
              "AugBaseMacroFone": f"{baseline['macro_f1']:.4f}",
              "AugAccuracyDelta": f"{augmented['accuracy'] - baseline['accuracy']:+.4f}",
              "AugMacroDelta": f"{augmented['macro_f1'] - baseline['macro_f1']:+.4f}"}
    (OUT / "baseline_values.tex").write_text("\n".join(
        f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items()), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); model_comparison(); oof_distribution(); ocr_groups(); quality_gate_summary(); baseline_values()
    print("Generated report figures")
