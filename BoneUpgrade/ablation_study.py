"""
ablation_study.py  (NEW FILE - run after main_pipeline.py; reuses the feature cache)

Same grouped, repeated outer CV and the same seeds as main_pipeline.py, so rows are
directly comparable. Answers Reviewer 1 points 26-27 and Reviewer 4 point 1/4:

  DenseNet121 -> SVM                         (deep branch alone)
  SIFT only / GLCM only / SIFT+GLCM -> FNN   (handcrafted branch alone, and its parts)
  SIFT+GLCM -> FNN without the Gaussian blur (is blurring justified?)
  SIFT+GLCM -> FNN without feature scaling   (what scaling does to the handcrafted branch)
  branch swap: SIFT+GLCM -> SVM, DenseNet -> FNN   (is 'SVM here, FNN there' arbitrary?)
  fusion: probability averaging, weighted averaging (weight chosen on inner OOF),
          feature-level concatenation -> SVM, stacking LR, stacking RF

Optional (slow, batch size 2): ABL_PAPER_FNN=1 adds the ORIGINAL paper's FNN setting
(5 fixed epochs, batch 2).
Run:  python ablation_study.py     (SMOKE=1 for a quick test)
Output: results/summary.txt (appended), results/table_ablation.csv
"""
import os
import csv
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from common import (SEED, DEFAULT_FNN_CFG, RESULTS_DIR, load_records, unpack, build_groups, smoke_subset,
                    get_features, StackedHybrid, SVMModel, FNNModel, make_boot_indices, eval_model,
                    ci_of, diff_ci, log, log_section)

SMOKE = os.environ.get("SMOKE") == "1"
N_REPEATS = 1 if SMOKE else 3
N_OUTER = 3 if SMOKE else 5
N_INNER = 3 if SMOKE else 5
N_BOOT = 100 if SMOKE else 500
PAPER_FNN = os.environ.get("ABL_PAPER_FNN") == "1"
FNN_CFG = dict(DEFAULT_FNN_CFG)
if SMOKE:
    FNN_CFG["max_epochs"] = 5

recs, rep = load_records()
paths, y, split, raw = unpack(recs)
groups, _ = build_groups(paths, y)
if SMOKE:
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]
N = len(y)

log_section(f"ABLATION STUDY  N={N} repeats={N_REPEATS} outer={N_OUTER}")
Xdn = get_features(paths, "Original", "dn")
Xsg = get_features(paths, "Original", "sg", blur=True)
Xsg_nb = get_features(paths, "Original", "sg", blur=False)

ROWS = ["DenseNet121 -> SVM",
        "SIFT only -> FNN", "GLCM only -> FNN", "SIFT+GLCM -> FNN",
        "SIFT+GLCM (no blur) -> FNN", "SIFT+GLCM -> FNN (no feature scaling)",
        "SIFT+GLCM -> SVM (branch swap)", "DenseNet121 -> FNN (branch swap)",
        "Probability averaging (0.5/0.5)", "Weighted averaging (inner-OOF weight)",
        "Feature concatenation -> SVM", "Stacking LR (primary)", "Stacking RF"]
if PAPER_FNN:
    ROWS.append("SIFT+GLCM -> FNN (paper setting: 5 epochs, batch 2)")
PA = {r: np.full((N_REPEATS, N), np.nan) for r in ROWS}
Xcat = np.hstack([Xdn, Xsg])

import tensorflow as tf
for r in range(N_REPEATS):
    seed_r = SEED + r
    outer = StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed_r)
    for k, (tr, te) in enumerate(outer.split(np.zeros(N), y, groups)):
        s = seed_r * 1000 + k
        log(f"[ablation repeat {r + 1}/{N_REPEATS} fold {k + 1}/{N_OUTER}]")
        sm = StackedHybrid(s, N_INNER, FNN_CFG).fit(Xdn[tr], Xsg[tr], y[tr], groups[tr])
        o = sm.predict(Xdn[te], Xsg[te])
        PA["DenseNet121 -> SVM"][r, te] = o["svm"]
        PA["SIFT+GLCM -> FNN"][r, te] = o["fnn"]
        PA["Stacking LR (primary)"][r, te] = o["stack_lr"]
        PA["Stacking RF"][r, te] = o["stack_rf"]
        PA["Probability averaging (0.5/0.5)"][r, te] = 0.5 * o["svm_ens"] + 0.5 * o["fnn_ens"]
        grid = np.linspace(0, 1, 11)
        w = grid[int(np.argmax([roc_auc_score(y[tr], g * sm.oof[:, 0] + (1 - g) * sm.oof[:, 1]) for g in grid]))]
        PA["Weighted averaging (inner-OOF weight)"][r, te] = w * o["svm_ens"] + (1 - w) * o["fnn_ens"]

        def fnn(Xa, scale=True, cfg=None):
            return FNNModel(s + 11, cfg or FNN_CFG, scale=scale).fit(Xa[tr], y[tr], groups[tr]).predict_proba(Xa[te])
        PA["SIFT only -> FNN"][r, te] = fnn(Xsg[:, :128])
        PA["GLCM only -> FNN"][r, te] = fnn(Xsg[:, 128:])
        PA["SIFT+GLCM (no blur) -> FNN"][r, te] = fnn(Xsg_nb)
        PA["SIFT+GLCM -> FNN (no feature scaling)"][r, te] = fnn(Xsg, scale=False)
        PA["DenseNet121 -> FNN (branch swap)"][r, te] = fnn(Xdn)
        PA["SIFT+GLCM -> SVM (branch swap)"][r, te] = SVMModel(s + 12).fit(Xsg[tr], y[tr], groups[tr]).predict_proba(Xsg[te])
        PA["Feature concatenation -> SVM"][r, te] = SVMModel(s + 13).fit(Xcat[tr], y[tr], groups[tr]).predict_proba(Xcat[te])
        if PAPER_FNN:
            PA["SIFT+GLCM -> FNN (paper setting: 5 epochs, batch 2)"][r, te] = fnn(
                Xsg, cfg=dict(fixed_epochs=5, batch_size=2))
        tf.keras.backend.clear_session()

boot_idx = make_boot_indices(groups, N_BOOT, SEED)
log_section("ABLATION RESULTS (pooled out-of-fold, mean over repeats, 95% cluster-bootstrap CI)")
log(f"majority-class baseline accuracy = {100 * max(y.mean(), 1 - y.mean()):.2f}%")
log(f"{'configuration':<56}{'balAcc':>8}{'[95% CI]':>18}{'sens':>7}{'spec':>7}{'MCC':>7}{'AUC':>7}{'PR-AUC(H)':>10}")
EVR, out_rows = {}, []
for name in ROWS:
    assert not np.isnan(PA[name]).any(), name
    pt, bs = eval_model(y, PA[name], 0.5, boot_idx)
    EVR[name] = (pt, bs)
    lo, hi = ci_of(bs, "bal_acc")
    log(f"{name:<56}{pt['bal_acc']:>8.4f}  [{lo:.3f},{hi:.3f}]{pt['sens']:>7.3f}{pt['spec']:>7.3f}"
        f"{pt['mcc']:>7.3f}{pt['auc']:>7.3f}{pt['pr_auc_healthy']:>10.3f}")
    out_rows.append([name, pt["bal_acc"], lo, hi, pt["sens"], pt["spec"], pt["mcc"], pt["auc"], pt["pr_auc_healthy"], pt["acc"]])
with open(os.path.join(RESULTS_DIR, "table_ablation.csv"), "w", newline="") as f:
    w_ = csv.writer(f)
    w_.writerow(["configuration", "bal_acc", "bal_acc_lo", "bal_acc_hi", "sens", "spec", "mcc", "auc", "pr_auc_healthy", "acc"])
    w_.writerows(out_rows)

log_section("DIFFERENCES vs DenseNet121 -> SVM (mean difference [95% cluster-bootstrap CI])")
ref = "DenseNet121 -> SVM"
for name in ROWS:
    if name == ref:
        continue
    s_ = []
    for mk in ["bal_acc", "mcc", "auc"]:
        d, (lo, hi) = diff_ci(EVR[name][1], EVR[ref][1], EVR[name][0], EVR[ref][0], mk)
        s_.append(f"{mk}={d:+.4f} [{lo:+.4f},{hi:+.4f}]")
    log(f"{name:<56}" + "  ".join(s_))
log("(CI containing 0 = no evidence of a difference from the deep branch alone.)")
