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
    values = [
        ("TF-IDF\ntext", .5643), ("HOG\nimage", .3662),
        ("CLIP\nlate", .6472), ("OCR+CLIP", .6560),
        ("probability\nensemble", .6686), ("BLIP\nlate", .6164),
        ("crop CLIP\nensemble", .6472),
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
    x = np.arange(3); ax.plot(x, base, "o-", label="OCR+CLIP", color="#7aa6c2", lw=2)
    ax.plot(x, ens, "o-", label="Probability ensemble", color="#d97757", lw=2)
    ax.set_xticks(x, ["Repeat 1", "Repeat 2", "Repeat 3"])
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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); model_comparison(); oof_distribution(); ocr_groups()
    print("Generated report figures")
