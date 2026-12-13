"""
baseline_backbones.py  (NEW FILE - replaces the old, wrong-task Figure 15 baselines)

Other frozen ImageNet backbones -> pooled features -> the SAME calibrated SVM, under the SAME
grouped repeated outer CV, seeds and bootstrap as main_pipeline.py (clean images).
DenseNet121 is recomputed here from the cache so every row uses an identical protocol.

Backbones: ResNet50, EfficientNetB0, EfficientNetV2S, ConvNeXtTiny (all in keras.applications).
ViT / Swin are not in keras.applications; add them via keras-hub or timm if you want them.

Run:  python baseline_backbones.py        (SMOKE=1 for a quick test;
      BB_LIST="ResNet50,EfficientNetB0" to choose a subset)
Output: results/summary.txt (appended), results/table_backbones.csv
"""
import os
import csv
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import applications as A
from sklearn.model_selection import StratifiedGroupKFold

from common import (SEED, RESULTS_DIR, CACHE_DIR, load_records, unpack, build_groups, smoke_subset,
                    get_features, _iter_gray_chunks, _hash_paths, SVMModel, make_boot_indices, eval_model,
                    ci_of, diff_ci, log, log_section)

SMOKE = os.environ.get("SMOKE") == "1"
N_REPEATS = 1 if SMOKE else 3
N_OUTER = 3 if SMOKE else 5
N_BOOT = 100 if SMOKE else 500
W = os.environ.get("HBFMID_DENSENET_WEIGHTS", "imagenet")        # 'none' for offline smoke tests
W = None if W.lower() == "none" else W
BATCH = int(os.environ.get("HBFMID_BATCH", "16"))
ALL = {"ResNet50": ("ResNet50", "resnet50"), "EfficientNetB0": ("EfficientNetB0", "efficientnet"),
       "EfficientNetV2S": ("EfficientNetV2S", "efficientnet_v2"), "ConvNeXtTiny": ("ConvNeXtTiny", "convnext")}
WANT = [b.strip() for b in os.environ.get("BB_LIST", ",".join(ALL)).split(",") if b.strip()]

recs, rep = load_records()
paths, y, split, raw = unpack(recs)
groups, _ = build_groups(paths, y)
if SMOKE:
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]
N = len(y)
log_section(f"BACKBONE BASELINES  N={N}")


def backbone_features(name):
    ctor, mod = ALL[name]
    fn = os.path.join(CACHE_DIR, f"bb_{name}_{_hash_paths(paths)}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    log(f"  extracting {name} features ...")
    model = getattr(A, ctor)(weights=W, include_top=False, pooling="avg")
    model.trainable = False
    prep = getattr(A, mod).preprocess_input
    out = []
    for imgs in _iter_gray_chunks(paths, "Original"):
        for s in range(0, len(imgs), BATCH):
            b = np.stack([cv2.resize(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), (224, 224)).astype(np.float32)
                          for g in imgs[s:s + BATCH]])
            out.append(model(prep(b), training=False).numpy())
    X = np.concatenate(out).astype(np.float32)
    np.save(fn, X)
    tf.keras.backend.clear_session()
    return X


FEATS = {"DenseNet121 (proposed backbone)": get_features(paths, "Original", "dn")}
for b in WANT:
    FEATS[b] = backbone_features(b)

PA = {k: np.full((N_REPEATS, N), np.nan) for k in FEATS}
for r in range(N_REPEATS):
    seed_r = SEED + r
    for k, (tr, te) in enumerate(StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed_r).split(np.zeros(N), y, groups)):
        for name, X in FEATS.items():
            PA[name][r, te] = SVMModel(seed_r * 1000 + k).fit(X[tr], y[tr], groups[tr]).predict_proba(X[te])
        log(f"[backbones repeat {r + 1}/{N_REPEATS} fold {k + 1}/{N_OUTER}]")

boot_idx = make_boot_indices(groups, N_BOOT, SEED)
log_section("BACKBONE -> calibrated SVM (pooled OOF, clean; mean over repeats, 95% cluster-bootstrap CI)")
log(f"majority-class baseline accuracy = {100 * max(y.mean(), 1 - y.mean()):.2f}%")
log(f"{'backbone':<34}{'dim':>6}{'acc':>8}{'balAcc':>8}{'[95% CI]':>18}{'sens':>7}{'spec':>7}{'MCC':>7}{'AUC':>7}")
EVB, rows = {}, []
for name in FEATS:
    pt, bs = eval_model(y, PA[name], 0.5, boot_idx)
    EVB[name] = (pt, bs)
    lo, hi = ci_of(bs, "bal_acc")
    log(f"{name:<34}{FEATS[name].shape[1]:>6}{pt['acc']:>8.4f}{pt['bal_acc']:>8.4f}  [{lo:.3f},{hi:.3f}]{pt['sens']:>7.3f}{pt['spec']:>7.3f}{pt['mcc']:>7.3f}{pt['auc']:>7.3f}")
    rows.append([name, FEATS[name].shape[1], pt["bal_acc"], lo, hi, pt["sens"], pt["spec"], pt["mcc"], pt["auc"], pt["acc"]])
with open(os.path.join(RESULTS_DIR, "table_backbones.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["backbone", "dim", "bal_acc", "lo", "hi", "sens", "spec", "mcc", "auc", "acc"]); w.writerows(rows)
ref = "DenseNet121 (proposed backbone)"
for name in FEATS:
    if name == ref:
        continue
    d, (lo, hi) = diff_ci(EVB[name][1], EVB[ref][1], EVB[name][0], EVB[ref][0], "bal_acc")
    log(f"  {name} minus DenseNet121: balAcc diff = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")