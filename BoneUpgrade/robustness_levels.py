"""
robustness_levels.py  (NEW FILE - nothing else needs editing)

Extends the robustness analysis (Reviewers 1 #9, 2, 3 #6):
  * THREE severity levels per degradation (mild / main / severe). The middle level is exactly the
    setting used in main_pipeline.py, so its features are reused from the cache.
  * per setting and model: AUC (threshold-free), sensitivity (recall), specificity, balanced
    accuracy, F1 for fracture AND for Healthy, MCC, predicted-fracture rate, confusion counts
  * two operating points: the default 0.5 and the threshold chosen on training folds (Youden)
  * confusion matrices for all major models on clean images
  * SIFT keypoint counts for every setting (images with ZERO keypoints, Reviewer 2)
  * PSNR and SSIM of every setting against the clean image (quantitative severity, Reviewer 1 #9)

Same folds, seeds and models as main_pipeline.py (so the 'Original' row reproduces it).

Degradations (applied to the 640x640 image BEFORE any preprocessing; seeded per image):
  Noise         additive zero-mean Gaussian, sigma in {10, 25*, 50} on the 0-255 scale, clipped to [0,255]
  Blur          Gaussian kernel k x k in {3x3, 5x5*, 9x9} (sigma derived from kernel size, OpenCV default)
  LowContrast   I' = alpha * I, alpha in {0.8, 0.6*, 0.4}
  LowResolution bilinear down-sampling by s in {0.75, 0.5*, 0.25}, then bilinear up-sampling to 640x640
  (* = setting used in main_pipeline.py)

Run:   python robustness_levels.py        (SMOKE=1 for a quick test)
Output: results/summary.txt (appended), results/table_robustness_levels.csv, table_keypoints.csv,
        table_image_quality.csv, results/fig_robustness_levels.png
"""
import os
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from skimage.metrics import structural_similarity

from common import (SEED, DEFAULT_FNN_CFG, RESULTS_DIR, CACHE_DIR, load_records, unpack, build_groups,
                    smoke_subset, get_features, _hash_paths, StackedHybrid, metrics_dict,
                    log, log_section, save_fig)

SMOKE = os.environ.get("SMOKE") == "1"
N_REPEATS = 1 if SMOKE else 3
N_OUTER = 3 if SMOKE else 5
N_INNER = 3 if SMOKE else 5
FNN_CFG = dict(DEFAULT_FNN_CFG)
if SMOKE:
    FNN_CFG["max_epochs"] = 5

LEVELS = {"Noise": ("sigma", [10, 25, 50]),
          "Blur": ("kernel", [3, 5, 9]),
          "LowContrast": ("alpha", [0.8, 0.6, 0.4]),
          "LowResolution": ("scale", [0.75, 0.5, 0.25])}
SETTINGS = [("Original", None)] + [(c, li) for c in LEVELS for li in range(3)]


def label(c, li):
    if c == "Original":
        return "Original"
    return f"{c} {LEVELS[c][0]}={LEVELS[c][1][li]}" + (" (main)" if li == 1 else "")


def apply_level(img, cond, li, rng):
    v = LEVELS[cond][1][li]
    if cond == "Noise":
        return np.clip(img.astype(np.float32) + rng.normal(0, v, img.shape), 0, 255).astype(np.uint8)
    if cond == "Blur":
        return cv2.GaussianBlur(img, (v, v), 0)
    if cond == "LowContrast":
        return cv2.convertScaleAbs(img, alpha=v, beta=0)
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (int(w * v), int(h * v))), (w, h))


def level_features(paths, cond, li, kind):
    if cond == "Original":
        return get_features(paths, "Original", kind)
    if li == 1:                                    # main setting: reuse main_pipeline's cached features
        return get_features(paths, cond, kind)
    fn = os.path.join(CACHE_DIR, f"lvl_{kind}_{cond}_{li}_{_hash_paths(paths)}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    log(f"  extracting {kind} features for {label(cond, li)} ({len(paths)} images, cached afterwards) ...")
    out = []
    for s in range(0, len(paths), 64):
        imgs = []
        for i in range(s, min(s + 64, len(paths))):
            g = cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE)
            imgs.append(apply_level(g, cond, li, np.random.default_rng(SEED * 1000 + i)))
        if kind == "dn":
            from densenet_extractor import extract_densenet_from_arrays
            out.append(extract_densenet_from_arrays(imgs))
        else:
            from sift_glcm_extractor import extract_sift_glcm_from_arrays
            out.append(extract_sift_glcm_from_arrays(imgs, blur=True))
    X = np.concatenate(out).astype(np.float32)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(fn, X)
    return X


def keypoint_stats(paths, cond, li):
    from sift_glcm_extractor import preprocess_gray, sift_vector
    n = []
    for i, p in enumerate(paths):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if cond != "Original":
            g = apply_level(g, cond, li, np.random.default_rng(SEED * 1000 + i))
        n.append(sift_vector(preprocess_gray(g, blur=True))[1])
    n = np.array(n)
    return int((n == 0).sum()), float(np.median(n)), int(n.min())


def quality_stats(paths, cond, li, n_max=150):
    """Mean PSNR (dB) and SSIM of the degraded image against the clean one (640x640, evenly spaced sample)."""
    ps, ss = [], []
    for i in np.linspace(0, len(paths) - 1, min(n_max, len(paths))).astype(int):
        g = cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE)
        d = apply_level(g, cond, li, np.random.default_rng(SEED * 1000 + int(i)))
        ps.append(cv2.PSNR(g, d)); ss.append(structural_similarity(g, d, data_range=255))
    return float(np.mean(ps)), float(np.mean(ss)), len(ps)


# ------------------------------------------------------------------ data
recs, rep = load_records()
paths, y, split, raw = unpack(recs)
groups, ginfo = build_groups(paths, y)
if SMOKE:
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]
N = len(y)
log_section(f"ROBUSTNESS AT THREE SEVERITY LEVELS  N={N} groups={len(np.unique(groups))} repeats={N_REPEATS}")
log("Levels (mild / main* / severe): Noise sigma 10/25*/50 | Blur kernel 3/5*/9 | LowContrast alpha 0.8/0.6*/0.4 | "
    "LowResolution scale 0.75/0.5*/0.25")

FEATS = {}
for c, li in SETTINGS:
    FEATS[(c, li)] = (level_features(paths, c, li, "dn"), level_features(paths, c, li, "sg"))
log("features ready for all settings")

# ------------------------------------------------------------------ SIFT keypoints
log_section("SIFT KEYPOINTS PER SETTING (images with zero keypoints are given a zero descriptor)")
log(f"{'setting':<34}{'images with 0 keypoints':>26}{'median keypoints':>20}{'min':>6}")
KP_ROWS = []
for c, li in SETTINGS:
    z, med, mn = keypoint_stats(paths, c, li)
    log(f"{label(c, li):<34}{z:>20} / {N}{med:>14.0f}{mn:>10}")
    KP_ROWS.append([label(c, li), z, N, med, mn])


log_section("IMAGE QUALITY OF EACH SETTING vs THE CLEAN IMAGE (quantitative severity)")
log("PSNR in dB (higher = closer to clean; ~40 dB barely visible, ~20 dB strong); SSIM from 1 (identical) to 0.")
log(f"{'setting':<34}{'PSNR (dB)':>11}{'SSIM':>8}")
Q_ROWS = []
for c, li in SETTINGS[1:]:
    p_, s_, nq = quality_stats(paths, c, li)
    log(f"{label(c, li):<34}{p_:>11.2f}{s_:>8.3f}")
    Q_ROWS.append([label(c, li), p_, s_, nq])
log(f"(mean over {nq} evenly spaced images)")

# ------------------------------------------------------------------ CV loop (same folds/seeds as main)
MODELS = ["svm", "fnn", "stack_lr", "stack_rf", "svm_ens", "fnn_ens"]
P = {m: {s: np.full((N_REPEATS, N), np.nan) for s in SETTINGS} for m in MODELS}
THR = {k: np.full((N_REPEATS, N), 0.5) for k in ("lr", "svm", "fnn")}
FOLD_ID = np.zeros((N_REPEATS, N), int)

import tensorflow as tf
log_section("CROSS-VALIDATION (identical folds and seeds to main_pipeline.py)")
for r in range(N_REPEATS):
    seed_r = SEED + r
    outer = StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed_r)
    for k, (tr, te) in enumerate(outer.split(np.zeros(N), y, groups)):
        sm = StackedHybrid(seed_r * 1000 + k, N_INNER, FNN_CFG).fit(
            FEATS[("Original", None)][0][tr], FEATS[("Original", None)][1][tr], y[tr], groups[tr])
        for s in SETTINGS:
            out = sm.predict(FEATS[s][0][te], FEATS[s][1][te])
            for m in MODELS:
                P[m][s][r, te] = out[m]
        THR["lr"][r, te] = sm.thr_lr; THR["svm"][r, te] = sm.thr_svm; THR["fnn"][r, te] = sm.thr_fnn
        FOLD_ID[r, te] = k
        log(f"[repeat {r + 1}/{N_REPEATS} fold {k + 1}/{N_OUTER}] done")
        tf.keras.backend.clear_session()


# ------------------------------------------------------------------ evaluation helpers
def evaluate(Parr, thr):
    ms = []
    for r in range(N_REPEATS):
        t = thr if np.isscalar(thr) else thr[r]
        m = metrics_dict(y, Parr[r], t, light=True)
        den = 2 * m["tn"] + m["fn"] + m["fp"]
        m["f1_h"] = 2 * m["tn"] / den if den else np.nan
        ms.append(m)
    o = {k: float(np.nanmean([m[k] for m in ms])) for k in
         ["acc", "sens", "spec", "bal_acc", "mcc", "f1", "f1_h", "pred_frac_rate"]}
    o.update({k: int(ms[0][k]) for k in ["tp", "fn", "fp", "tn"]})       # counts: repeat 1
    return o


def fold_auc(Parr):
    v = []
    for r in range(N_REPEATS):
        for k in range(N_OUTER):
            mk = FOLD_ID[r] == k
            if len(np.unique(y[mk])) == 2:
                v.append(roc_auc_score(y[mk], Parr[r][mk]))
    return float(np.mean(v)), len(v)


NAMES = {"svm": "DenseNet->SVM", "fnn": "SIFT+GLCM->FNN", "stack_lr": "Stacked LR", "stack_rf": "Stacked RF",
         "svm_ens": "DenseNet->SVM(ens)", "fnn_ens": "SIFT+GLCM->FNN(ens)"}
OP05 = [("svm", 0.5), ("fnn", 0.5), ("stack_lr", 0.5), ("stack_rf", 0.5)]
OPY = [("svm_ens", THR["svm"]), ("fnn_ens", THR["fnn"]), ("stack_lr", THR["lr"])]

# ------------------------------------------------------------------ table 1: AUC
log_section("TABLE 1 - THRESHOLD-FREE: AUC (mean over folds that contain both classes)")
log(f"{'setting':<34}{'DenseNet->SVM':>16}{'SIFT+GLCM->FNN':>17}{'Stacked LR':>13}")
auc_tab = {}
n_folds_auc = None
for s in SETTINGS:
    a = {m: fold_auc(P[m][s]) for m in ("svm", "fnn", "stack_lr")}
    n_folds_auc = a["svm"][1]
    auc_tab[s] = {m: a[m][0] for m in a}
    log(f"{label(*s):<34}{a['svm'][0]:>16.3f}{a['fnn'][0]:>17.3f}{a['stack_lr'][0]:>13.3f}")
log(f"(per-fold AUCs averaged over {n_folds_auc} folds that contain both classes; chance = 0.5)")

# ------------------------------------------------------------------ table 2: Youden operating point
log_section("TABLE 2 - AT THE THRESHOLD CHOSEN ON TRAINING FOLDS (Youden, fixed on clean data, NOT re-tuned per degradation)")
log("recall = sensitivity (fracture). F1(F) = F1 for fracture, F1(H) = F1 for Healthy. Counts = TP FN FP TN (repeat 1).")
log(f"{'setting':<34}{'model':<22}{'recall':>7}{'spec':>7}{'balAcc':>8}{'F1(F)':>7}{'F1(H)':>7}{'MCC':>7}   TP FN FP TN")
rows = []
bal_y = {}
for s in SETTINGS:
    for m, thr in OPY:
        e = evaluate(P[m][s], thr)
        bal_y[(s, m)] = e["bal_acc"]
        log(f"{label(*s):<34}{NAMES[m]:<22}{e['sens']:>7.3f}{e['spec']:>7.3f}{e['bal_acc']:>8.3f}{e['f1']:>7.3f}{e['f1_h']:>7.3f}"
            f"{e['mcc']:>7.3f}   {e['tp']} {e['fn']} {e['fp']} {e['tn']}")
        rows.append([label(*s), NAMES[m], "Youden(train folds)", e["sens"], e["spec"], e["bal_acc"], e["f1"], e["f1_h"],
                     e["mcc"], e["acc"], e["pred_frac_rate"], e["tp"], e["fn"], e["fp"], e["tn"]])
for s in SETTINGS:
    for m, thr in OP05:
        e = evaluate(P[m][s], thr)
        rows.append([label(*s), NAMES[m], "0.5", e["sens"], e["spec"], e["bal_acc"], e["f1"], e["f1_h"],
                     e["mcc"], e["acc"], e["pred_frac_rate"], e["tp"], e["fn"], e["fp"], e["tn"]])

log_section("TABLE 3 - AT THE DEFAULT THRESHOLD 0.5: fraction of images predicted 'fracture' (1.000 = collapsed to all-fracture)")
log(f"{'setting':<34}" + "".join(f"{NAMES[m]:>20}" for m, _ in OP05))
for s in SETTINGS:
    log(f"{label(*s):<34}" + "".join(f"{evaluate(P[m][s], 0.5)['pred_frac_rate']:>20.3f}" for m, _ in OP05))

# ------------------------------------------------------------------ confusion matrices (clean)
log_section("CONFUSION MATRICES, CLEAN IMAGES (repeat 1; rows = true, columns = predicted)")
log(f"majority-class baseline: all {int(y.sum())} fracture images correct, all {int((y == 0).sum())} Healthy images wrong")
for m, thr in OP05 + OPY:
    e = evaluate(P[m][("Original", None)], thr)
    op = "0.5" if np.isscalar(thr) else "Youden"
    log(f"{NAMES[m]:<22} @{op:<7} Fracture: TP={e['tp']:<5} FN={e['fn']:<5} | Healthy: FP={e['fp']:<4} TN={e['tn']:<4}"
        f"   (sens {e['sens']:.3f}, spec {e['spec']:.3f})")

with open(os.path.join(RESULTS_DIR, "table_robustness_levels.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting", "model", "threshold", "recall_sens", "spec", "bal_acc", "f1_fracture", "f1_healthy", "mcc",
                "acc", "pred_fracture_rate", "TP", "FN", "FP", "TN"])
    w.writerows(rows)
with open(os.path.join(RESULTS_DIR, "table_image_quality.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting", "psnr_db", "ssim", "n_images"]); w.writerows(Q_ROWS)
with open(os.path.join(RESULTS_DIR, "table_keypoints.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting", "images_zero_keypoints", "n_images", "median_keypoints", "min_keypoints"])
    w.writerows(KP_ROWS)

# ------------------------------------------------------------------ figure
fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharey="row")
cols = {"svm": "#0072B2", "fnn": "#E69F00", "stack_lr": "#009E73"}
for j, c in enumerate(LEVELS):
    vals = LEVELS[c][1]
    for m in ("svm", "fnn", "stack_lr"):
        axes[0, j].plot(range(3), [auc_tab[(c, li)][m] for li in range(3)], marker="o", color=cols[m], label=NAMES[m])
        axes[0, j].axhline(auc_tab[("Original", None)][m], color=cols[m], ls=":", lw=1)
    ym = {"svm": "svm_ens", "fnn": "fnn_ens", "stack_lr": "stack_lr"}
    for m in ("svm", "fnn", "stack_lr"):
        axes[1, j].plot(range(3), [bal_y[((c, li), ym[m])] for li in range(3)], marker="o", color=cols[m])
        axes[1, j].axhline(bal_y[(("Original", None), ym[m])], color=cols[m], ls=":", lw=1)
    for r_ in (0, 1):
        axes[r_, j].set_xticks(range(3)); axes[r_, j].set_xticklabels([str(v) for v in vals])
        axes[r_, j].set_xlabel(f"{c}: {LEVELS[c][0]}  (mild -> severe)"); axes[r_, j].grid(True)
    axes[0, j].set_title(c)
axes[0, 0].set_ylabel("AUC (per-fold mean)"); axes[1, 0].set_ylabel("Balanced accuracy (clean-data Youden threshold)")
axes[0, 0].legend(fontsize=8)
plt.suptitle("Robustness at three severity levels (dotted = clean images)")
save_fig("fig_robustness_levels", plt)
log_section("DONE - paste results/summary.txt (the sections above) back")
