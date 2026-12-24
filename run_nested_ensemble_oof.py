#!/usr/bin/env python3
"""Nested OOF weight tuning for the multimodal probability ensemble."""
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
            "weighted_f1": float(f1_score(y, pred, average="weighted"))}


def fit_components(texts, ocr, clip_text, clip_image, fit, pred, y):
    joint_fit, joint_pred = text_features(
        [texts[i] + " <ocr> " + ocr[i] for i in fit],
        [texts[i] + " <ocr> " + ocr[i] for i in pred])
    jm = classifier().fit(joint_fit, y[fit])
    tm = classifier().fit(clip_text[fit], y[fit])
    im = classifier().fit(clip_image[fit], y[fit])
    p_joint = aligned(jm, joint_pred)
    p_text = aligned(tm, clip_text[pred])
    p_image = aligned(im, clip_image[pred])
    return {"text_ocr": p_joint,
            "clip_late": .65*p_text + .35*p_image,
            "ocr_clip": .5*p_joint + .5*p_image,
            "clip_image": p_image}


def tune(probs, y):
    best = None
    grid = np.arange(0, 1.01, .25)
    for a in grid:
        for b in grid:
            for c in grid:
                if a+b+c > 1.0001: continue
                d = 1-a-b-c
                p = a*probs["text_ocr"] + b*probs["clip_late"] + c*probs["ocr_clip"] + d*probs["clip_image"]
                for boost in (1.0, 1.05, 1.10):
                    q = p.copy(); q[:, LABELS.index("neutral")] *= boost
                    score = f1_score(y, np.asarray(LABELS)[q.argmax(1)], average="macro")
                    if best is None or score > best[0]:
                        best = (float(score), (float(a), float(b), float(c), float(d), float(boost)))
    return best


def mix(probs, weights):
    a,b,c,d,boost = weights
    p = a*probs["text_ocr"] + b*probs["clip_late"] + c*probs["ocr_clip"] + d*probs["clip_image"]
    p[:, LABELS.index("neutral")] *= boost
    return p


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-zip",type=Path,required=True)
    ap.add_argument("--seed",type=int,default=2025); ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--outer-folds",type=int,default=5); ap.add_argument("--inner-folds",type=int,default=3)
    args=ap.parse_args(); out=Path("artifacts")
    clip=np.load(out/"clip_embeddings.npz",allow_pickle=False); ids_cache=list(clip["guids"].astype(str))
    ct_all,ci_all=clip["text"],clip["image"]
    ocr=json.loads((out/"ocr_text.json").read_text(encoding="utf-8")); ocr_by=dict(zip(ocr["guids"],ocr["texts"]))
    with zipfile.ZipFile(args.data_zip.resolve()) as zf:
        root, rows, test_rows=load_manifest(zf); ids=[r["guid"] for r in rows+test_rows]
        texts=[clean_text(zf.read(f"{root}data/{g}.txt").decode("utf-8",errors="replace")) for g in ids]
    lookup={g:i for i,g in enumerate(ids_cache)}; order=np.asarray([lookup[g] for g in ids])
    ct_all,ci_all=ct_all[order],ci_all[order]; ocr_all=[clean_text(ocr_by.get(g,"")) for g in ids]
    n=len(rows); y=np.asarray([r["tag"] for r in rows]); ct,ci=ct_all[:n],ci_all[:n]
    outer=RepeatedStratifiedKFold(n_splits=args.outer_folds,n_repeats=args.repeats,random_state=args.seed)
    fold_results=[]; repeat_buffers=[{"gold":[],"pred":[]} for _ in range(args.repeats)]
    for split_no,(fit_idx,test_idx) in enumerate(outer.split(np.zeros(n),y)):
        repeat=split_no//args.outer_folds; print(f"Nested OOF repeat {repeat+1}/{args.repeats}, fold {split_no%args.outer_folds+1}/{args.outer_folds}",flush=True)
        inner=StratifiedKFold(n_splits=args.inner_folds,shuffle=True,random_state=args.seed+split_no)
        inner_probs={k:[] for k in ("text_ocr","clip_late","ocr_clip","clip_image")}; inner_y=[]
        for inner_fit,inner_val in inner.split(fit_idx,y[fit_idx]):
            a,b=fit_idx[inner_fit],fit_idx[inner_val]
            pp=fit_components(texts,ocr_all,ct,ci,a,b,y)
            for k in inner_probs: inner_probs[k].append(pp[k])
            inner_y.extend(y[b].tolist())
        inner_probs={k:np.vstack(v) for k,v in inner_probs.items()}; inner_y=np.asarray(inner_y)
        weights=tune(inner_probs,inner_y)[1]
        outer_probs=fit_components(texts,ocr_all,ct,ci,fit_idx,test_idx,y)
        pred=np.asarray(LABELS)[mix(outer_probs,weights).argmax(1)]
        fold_metric=metric(y[test_idx],pred); fold_results.append({"repeat":repeat+1,"fold":split_no%args.outer_folds+1,"weights":weights,"metrics":fold_metric})
        repeat_buffers[repeat]["gold"].extend(y[test_idx].tolist()); repeat_buffers[repeat]["pred"].extend(pred.tolist())
    repeats=[{"repeat":i+1,"metrics":metric(np.asarray(x["gold"]),np.asarray(x["pred"]))} for i,x in enumerate(repeat_buffers)]
    vals=np.asarray([r["metrics"]["macro_f1"] for r in repeats]); acc=np.asarray([r["metrics"]["accuracy"] for r in repeats])
    result={"seed":args.seed,"outer_folds":args.outer_folds,"inner_folds":args.inner_folds,"repeats":args.repeats,
            "nested_oof_macro_f1_mean":float(vals.mean()),"nested_oof_macro_f1_std":float(vals.std(ddof=1)),
            "nested_oof_accuracy_mean":float(acc.mean()),"nested_oof_accuracy_std":float(acc.std(ddof=1)),
            "repeats_detail":repeats,"fold_detail":fold_results}
    (out/"nested_ensemble_oof_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
