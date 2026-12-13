"""
main_pipeline.py  (REPLACES your current file - keep the old one as main_pipeline_old.py)

Leakage-controlled evaluation of the stacked DenseNet121+SVM / SIFT-GLCM+FNN hybrid.

PROTOCOL
  * binary task: Healthy (class 2) vs any fracture class (0,1,3-9)
  * all images are grouped by source image (Roboflow augmented copies + near-duplicate hashes)
  * PRIMARY ANALYSIS: repeated, grouped, stratified outer CV over ALL images with pooled
    out-of-fold predictions (every Healthy image is scored; no separate 12-image test set)
  * everything that is fitted (scaler, SVM + Platt calibration, FNN + early stopping, class
    weights, meta-classifier, Youden threshold) is fitted inside the training part of a fold
  * meta-features = out-of-fold P(fracture) of each branch (2-D)
  * robustness: held-out images of each outer fold are corrupted in memory (seeded) and scored
    with that fold's models -> every condition is evaluated on all images
  * CIs: cluster bootstrap over source groups; tests: corrected resampled t-test + Wilcoxon,
    Holm correction, paired effect sizes
Run:  python main_pipeline.py     (SMOKE=1 python main_pipeline.py  for a quick test)
Outputs: results/summary.txt (paste it back), results/*.png|pdf|csv
"""
import os
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

from common import (SEED, CLASS_NAMES, FRACTURE_CLASSES, CONDITIONS, DEFAULT_FNN_CFG, RESULTS_DIR,
                    load_records, unpack, build_groups, smoke_subset, get_features, StackedHybrid,
                    metrics_from, metrics_dict, make_boot_indices, eval_model, ci_of, fmt, diff_ci,
                    cp_ci, corrected_resampled_ttest, wilcoxon_report, cohens_dz, holm,
                    calibration_slope_intercept, log, log_section, save_fig)

SMOKE = os.environ.get("SMOKE") == "1"
N_REPEATS = 1 if SMOKE else 3          # different seeds -> different group splits and inits
N_OUTER = 3 if SMOKE else 5
N_INNER = 3 if SMOKE else 5
N_BOOT = 100 if SMOKE else 1000
MAKE_PROJECTIONS = not SMOKE
FNN_CFG = dict(DEFAULT_FNN_CFG)
if SMOKE:
    FNN_CFG["max_epochs"] = 5
# To mimic the ORIGINAL paper's FNN instead: FNN_CFG.update(fixed_epochs=5, batch_size=2)

os.makedirs(RESULTS_DIR, exist_ok=True)
log_section(f"RUN CONFIG  smoke={SMOKE} repeats={N_REPEATS} outer={N_OUTER} inner={N_INNER} boot={N_BOOT}")
log("FNN config:", FNN_CFG)

# =========================================================================== data
recs, rep = load_records()
paths, y, split, raw = unpack(recs)
groups, ginfo = build_groups(paths, y)
if SMOKE:
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; split = split[idx]; groups = groups[idx]
    raw = [raw[i] for i in idx]
N = len(y)
log_section("DATASET")
for s, c in rep.items():
    log(f"{s}: found={c['found']} kept={c['kept']} missing_label={c['missing_label']} "
        f"empty_label={c['empty_label']} mixed={c['mixed']} unmapped={c['unmapped']}")
log(f"images used={N}  fracture={int(y.sum())}  Healthy={int((y == 0).sum())}  "
    f"majority-class baseline accuracy={100 * max(y.mean(), 1 - y.mean()):.2f}%")
log(f"source groups={len(np.unique(groups))} (filename sources={ginfo['n_filename_sources']}, "
    f"pHash merges={ginfo['phash_merges']}, mixed-class groups={ginfo['mixed_class_groups']})")

log_section("FEATURE EXTRACTION (cached)")
t0 = time.perf_counter()
FEATS = {c: (get_features(paths, c, "dn"), get_features(paths, c, "sg")) for c in CONDITIONS}
log(f"features ready in {time.perf_counter() - t0:.0f}s   DenseNet dim={FEATS['Original'][0].shape[1]}  "
    f"SIFT+GLCM dim={FEATS['Original'][1].shape[1]}")
from sift_glcm_extractor import extract_sift_glcm_from_arrays
import cv2
_probe = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths[:min(N, 300)]]
_, kst = extract_sift_glcm_from_arrays(_probe, return_stats=True)
log(f"SIFT keypoint stats (first {kst['images']} images): no_keypoints={kst['no_keypoints']} "
    f"median={kst['kp_median']:.0f} min={kst['kp_min']} max={kst['kp_max']}")

# =========================================================================== CV loop
MODELS = ["svm", "fnn", "stack_lr", "stack_rf", "svm_ens", "fnn_ens"]   # *_ens = the inner-fold ensembles that feed the stack
P = {m: {c: np.full((N_REPEATS, N), np.nan) for c in CONDITIONS} for m in MODELS}
THR = np.full((N_REPEATS, N), 0.5)                       # per-sample Youden thr of stack_lr
THR_SVM = np.full((N_REPEATS, N), 0.5); THR_FNN = np.full((N_REPEATS, N), 0.5)
FOLD_ID = np.zeros((N_REPEATS, N), int)
PHI = {c: np.full((N_REPEATS, N, 2), np.nan) for c in CONDITIONS}
MI = {c: np.full((N_REPEATS, N, 2), np.nan) for c in CONDITIONS}
FOLD_ACC = {m: [] for m in MODELS}
COEFS, EPOCHS, TIMING = [], [], {}
fold_sizes = []

log_section("OUTER CROSS-VALIDATION")
import tensorflow as tf
for r in range(N_REPEATS):
    seed_r = SEED + r
    outer = StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed_r)
    for k, (tr, te) in enumerate(outer.split(np.zeros(N), y, groups)):
        t0 = time.perf_counter()
        sm = StackedHybrid(seed_r * 1000 + k, N_INNER, FNN_CFG).fit(
            FEATS["Original"][0][tr], FEATS["Original"][1][tr], y[tr], groups[tr])
        fit_s = time.perf_counter() - t0
        for c in CONDITIONS:
            out = sm.predict(FEATS[c][0][te], FEATS[c][1][te])
            for m in MODELS:
                P[m][c][r, te] = out[m]
            MI[c][r, te] = out["meta_in"]
            PHI[c][r, te] = sm.meta_lr.coef_[0] * (out["meta_in"] - sm.oof.mean(0))   # exact linear SHAP
            if c == "Original":
                for m in MODELS:
                    FOLD_ACC[m].append(float(np.mean((out[m] >= 0.5) == y[te])))
        THR[r, te] = sm.thr_lr; THR_SVM[r, te] = sm.thr_svm; THR_FNN[r, te] = sm.thr_fnn; FOLD_ID[r, te] = k
        COEFS.append(sm.meta_lr.coef_[0].copy())
        EPOCHS += sm.epochs_chosen
        fold_sizes.append((len(tr), len(te)))
        if r == 0 and k == 0:                              # inference timing on this fold's models
            Xd, Xs = FEATS["Original"][0][te], FEATS["Original"][1][te]
            t1 = time.perf_counter(); [m.predict_proba(Xd) for m in sm.inner_svm]
            t_svm = (time.perf_counter() - t1) / len(te) * 1000
            t1 = time.perf_counter(); [m.predict_proba(Xs) for m in sm.inner_fnn]
            t_fnn = (time.perf_counter() - t1) / len(te) * 1000
            mi = sm.predict(Xd, Xs)["meta_in"]
            t1 = time.perf_counter(); sm.meta_lr.predict_proba(mi)
            t_meta = (time.perf_counter() - t1) / len(te) * 1000
            try:
                n_sv = int(sum(len(cc.estimator.support_) for cc in sm.svm_full.clf.calibrated_classifiers_))
            except Exception:
                n_sv = -1
            TIMING.update(svm_ens_ms=t_svm, fnn_ens_ms=t_fnn, meta_ms=t_meta,
                          fnn_params=sm.fnn_full.n_params(), n_support=n_sv)
        log(f"[repeat {r + 1}/{N_REPEATS} fold {k + 1}/{N_OUTER}] train={len(tr)} test={len(te)} "
            f"healthy_in_test={int((y[te] == 0).sum())} fit={fit_s:.0f}s  "
            f"acc svm={FOLD_ACC['svm'][-1]:.3f} fnn={FOLD_ACC['fnn'][-1]:.3f} stackLR={FOLD_ACC['stack_lr'][-1]:.3f}")
        tf.keras.backend.clear_session()

for m in MODELS:
    for c in CONDITIONS:
        assert not np.isnan(P[m][c]).any(), "some images were never predicted"

# =========================================================================== analysis
boot_idx = make_boot_indices(groups, N_BOOT, SEED)
base_rate = max(y.mean(), 1 - y.mean())

log_section("PRIMARY RESULTS: pooled out-of-fold, clean images (mean over repeats; 95% cluster-bootstrap CI)")
log(f"Majority-class baseline (predict 'fracture' for all): accuracy={100 * base_rate:.2f}  sens=100  spec=0")
rows = [("DenseNet121 -> SVM", "svm", 0.5), ("SIFT+GLCM -> FNN", "fnn", 0.5),
        ("Stacked LR (primary)", "stack_lr", 0.5), ("Stacked RF (secondary)", "stack_rf", 0.5),
        ("Stacked LR, Youden thr (nested)", "stack_lr", THR),
        ("DenseNet->SVM (ensemble), Youden thr", "svm_ens", THR_SVM),
        ("SIFT+GLCM->FNN (ensemble), Youden thr", "fnn_ens", THR_FNN)]
EV = {}
table = []
for name, key, thr in rows:
    pt, bs = eval_model(y, P[key]["Original"], thr, boot_idx)
    EV[name] = (pt, bs)
    log(f"\n{name}")
    for mk, lab in [("acc", "Accuracy"), ("sens", "Sensitivity (fracture)"), ("spec", "Specificity (Healthy)"),
                    ("bal_acc", "Balanced accuracy"), ("mcc", "MCC"), ("ppv", "PPV"), ("npv", "NPV (Healthy)"),
                    ("f1", "F1 (fracture)")]:
        log(f"   {lab:<28}{fmt(pt, bs, mk)}")
    for mk, lab in [("auc", "ROC-AUC"), ("pr_auc_healthy", "PR-AUC (Healthy=positive)"),
                    ("pr_auc_fracture", "PR-AUC (fracture=positive)"), ("brier", "Brier")]:
        log(f"   {lab:<28}{fmt(pt, bs, mk, pct=False)}")
    table.append([name] + [f"{pt[k]:.4f}" for k in ["acc", "sens", "spec", "bal_acc", "mcc", "auc", "pr_auc_healthy", "brier"]]
                 + [f"{ci_of(bs, 'bal_acc')[0]:.4f}-{ci_of(bs, 'bal_acc')[1]:.4f}",
                    f"{ci_of(bs, 'spec')[0]:.4f}-{ci_of(bs, 'spec')[1]:.4f}"])
with open(os.path.join(RESULTS_DIR, "table_primary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "acc", "sens", "spec", "bal_acc", "mcc", "auc", "pr_auc_healthy", "brier",
                "bal_acc_CI", "spec_CI"])
    w.writerows(table)


log_section("THRESHOLD-FREE DIAGNOSTICS (is a low pooled AUC real, or a pooling artifact?)")
log("pooled AUC = all folds merged; per-fold AUC = mean over folds that contain both classes;")
log("rank-normalised AUC = scores converted to within-fold percentiles first (removes fold-to-fold calibration shifts).")
log(f"{'model':<10}{'pooled AUC':>12}{'per-fold AUC (mean+/-SD, n folds)':>38}{'rank-norm pooled AUC':>24}")
for m_ in ["svm", "svm_ens", "fnn", "fnn_ens", "stack_lr", "stack_rf"]:
    pooled, perfold, rn = [], [], []
    for r_ in range(N_REPEATS):
        p_ = P[m_]["Original"][r_]
        pooled.append(roc_auc_score(y, p_))
        z_ = np.zeros(N)
        for k_ in range(N_OUTER):
            mk_ = FOLD_ID[r_] == k_
            z_[mk_] = rankdata(p_[mk_]) / mk_.sum()
            if len(np.unique(y[mk_])) == 2:
                perfold.append(roc_auc_score(y[mk_], p_[mk_]))
        rn.append(roc_auc_score(y, z_))
    log(f"{m_:<10}{np.mean(pooled):>12.3f}{np.mean(perfold):>22.3f} +/- {np.std(perfold):.3f}  (n={len(perfold)}){np.mean(rn):>16.3f}")
prev_ = y.mean()
log(f"Brier score of a constant 'always predict prevalence' model = {prev_ * (1 - prev_):.4f}  "
    "(a model must beat this to carry any probability information)")

log_section("PAIRED DIFFERENCES (stack minus comparator), mean over repeats, 95% cluster-bootstrap CI")
pairs = [("Stacked LR - SVM", "Stacked LR (primary)", "DenseNet121 -> SVM"),
         ("Stacked LR - FNN", "Stacked LR (primary)", "SIFT+GLCM -> FNN"),
         ("Stacked RF - SVM", "Stacked RF (secondary)", "DenseNet121 -> SVM"),
         ("SVM - FNN", "DenseNet121 -> SVM", "SIFT+GLCM -> FNN")]
for lab, a, b in pairs:
    s = []
    for mk in ["bal_acc", "mcc", "auc", "sens", "spec"]:
        d, (lo, hi) = diff_ci(EV[a][1], EV[b][1], EV[a][0], EV[b][0], mk)
        s.append(f"{mk}={d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    log(f"{lab:<20}" + "  ".join(s))
log("(A CI that contains 0 means: no evidence of a difference.)")

log_section("FOLD-LEVEL ACCURACY TESTS (clean images)")
n_tr = np.mean([a for a, _ in fold_sizes]); n_te = np.mean([b for _, b in fold_sizes])
for m in MODELS:
    a = np.array(FOLD_ACC[m])
    log(f"{m:<9} fold accuracy mean={a.mean():.4f}  SD={a.std(ddof=1):.4f}  "
        f"95%CI half-width(1.96*SD/sqrt(k))={1.96 * a.std(ddof=1) / np.sqrt(len(a)):.4f}  (k={len(a)} folds)")
comp = [("stack_lr", "svm"), ("stack_lr", "fnn"), ("stack_rf", "svm"), ("stack_rf", "fnn")]
tp_list = []
stat_rows = []
for a_, b_ in comp:
    t, p = corrected_resampled_ttest(FOLD_ACC[a_], FOLD_ACC[b_], n_tr, n_te)
    ws, wp, nz = wilcoxon_report(FOLD_ACC[a_], FOLD_ACC[b_])
    tp_list.append(p)
    stat_rows.append((a_, b_, t, p, ws, wp, nz, cohens_dz(FOLD_ACC[a_], FOLD_ACC[b_])))
adj = holm(tp_list)
for (a_, b_, t, p, ws, wp, nz, dz), pa in zip(stat_rows, adj):
    log(f"{a_} vs {b_}: corrected t={t:+.3f} p={p:.4f} (Holm {pa:.4f}) | Wilcoxon W={ws} p={wp:.4f} zeros={nz} | Cohen dz={dz:+.3f}")
with open(os.path.join(RESULTS_DIR, "table_stats.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["a", "b", "t_corrected", "p", "p_holm", "wilcoxon_W", "wilcoxon_p", "zeros", "cohen_dz"])
    for (a_, b_, t, p, ws, wp, nz, dz), pa in zip(stat_rows, adj):
        w.writerow([a_, b_, t, p, pa, ws, wp, nz, dz])

log_section("ROBUSTNESS TO SIMULATED DEGRADATION (pooled OOF; accuracy alone is misleading)")
log(f"{'condition':<14}{'model':<10}{'acc':>8}{'sens':>8}{'spec':>8}{'balAcc [95% CI]':>26}{'pred-fracture rate':>20}  note")
rob_rows = []
for c in CONDITIONS:
    for m in ["svm", "fnn", "stack_lr"]:
        pt, bs = eval_model(y, P[m][c], 0.5, boot_idx, light=True)
        lo, hi = ci_of(bs, "bal_acc")
        note = "COLLAPSED to all-fracture" if pt["pred_frac_rate"] > 0.99 else ""
        log(f"{c:<14}{m:<10}{pt['acc']:>8.4f}{pt['sens']:>8.4f}{pt['spec']:>8.4f}"
            f"{pt['bal_acc']:>12.4f} [{lo:.3f},{hi:.3f}]{pt['pred_frac_rate']:>14.3f}   {note}")
        rob_rows.append([c, m, pt["acc"], pt["sens"], pt["spec"], pt["bal_acc"], pt["pred_frac_rate"]])
with open(os.path.join(RESULTS_DIR, "table_robustness.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["condition", "model", "acc", "sens", "spec", "bal_acc", "pred_fracture_rate"])
    w.writerows(rob_rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (idx_, ttl) in zip(axes, [(5, "Balanced accuracy"), (4, "Specificity (Healthy)")]):
    for m, lab in [("svm", "DenseNet->SVM"), ("fnn", "SIFT+GLCM->FNN"), ("stack_lr", "Stacked LR")]:
        ax.plot(CONDITIONS, [rr[idx_] for rr in rob_rows if rr[1] == m], marker="o", label=lab)
    ax.set_title(ttl + " under simulated degradation"); ax.set_ylim(0, 1.02); ax.grid(True); ax.legend()
    ax.tick_params(axis="x", rotation=15)
save_fig("fig_robustness", plt)

log_section("META-CLASSIFIER RELIANCE (exact linear SHAP: phi_j = coef_j * (x_j - E[x_j]))")
coef = np.mean(COEFS, axis=0)
mi_all = MI["Original"][0]
log(f"mean LR coefficients over folds: SVM-prob={coef[0]:+.3f}  FNN-prob={coef[1]:+.3f}")
log(f"meta-feature SD (clean, pooled): SVM-prob={mi_all[:, 0].std():.4f}  FNN-prob={mi_all[:, 1].std():.4f}")
log("NOTE: |SHAP| = |coef| x |x - mean|, so it grows with a feature's spread; it measures reliance on")
log("a branch's output, not how trustworthy that branch is.")
log(f"{'condition':<15}{'SVM |SHAP|':>12}{'FNN |SHAP|':>12}{'  (Healthy imgs: SVM / FNN)':>30}")
shap_rows = []
for c in CONDITIONS:
    phi = np.nanmean(np.abs(PHI[c]), axis=0)       # (N,2) mean over repeats
    h = y == 0
    log(f"{c:<15}{phi[:, 0].mean():>12.4f}{phi[:, 1].mean():>12.4f}{phi[h, 0].mean():>16.4f} /{phi[h, 1].mean():>8.4f}")
    shap_rows.append([c, phi[:, 0].mean(), phi[:, 1].mean(), phi[h, 0].mean(), phi[h, 1].mean()])
with open(os.path.join(RESULTS_DIR, "table_shap.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["condition", "svm_abs_shap", "fnn_abs_shap", "svm_abs_shap_healthy", "fnn_abs_shap_healthy"])
    w.writerows(shap_rows)
x = np.arange(len(CONDITIONS)); wd = 0.35
plt.figure(figsize=(9, 4.8))
plt.bar(x - wd / 2, [r_[1] for r_ in shap_rows], wd, label="DenseNet121->SVM", color="steelblue", edgecolor="black")
plt.bar(x + wd / 2, [r_[2] for r_ in shap_rows], wd, label="SIFT+GLCM->FNN", color="coral", edgecolor="black")
plt.xticks(x, CONDITIONS, rotation=15); plt.ylabel("Mean |SHAP| (meta-classifier input)"); plt.legend()
plt.title("Reliance of the LR meta-classifier on each branch output")
save_fig("fig_shap_degradation", plt)
try:
    import shap
    shap.summary_plot(PHI["Original"][0], MI["Original"][0], feature_names=["SVM P(fracture)", "FNN P(fracture)"], show=False)
    save_fig("fig_shap_beeswarm", plt)
except Exception as e:                                   # shap is optional here
    log("(shap beeswarm skipped:", e, ")")

log_section("CALIBRATION (pooled OOF, repeat 1, clean)")
cal_rows = []
plt.figure(figsize=(5.5, 5))
for m, lab in [("svm", "DenseNet->SVM"), ("fnn", "SIFT+GLCM->FNN"), ("stack_lr", "Stacked LR")]:
    p = P[m]["Original"][0]
    sl, ic = calibration_slope_intercept(y, p)
    br = float(np.mean((p - y) ** 2))
    log(f"{lab:<18} Brier={br:.4f}  calibration slope={sl:.3f}  intercept={ic:+.3f}  (ideal 1 / 0)")
    cal_rows.append([lab, br, sl, ic])
    fr, mp = calibration_curve(1 - y, 1 - p, n_bins=8, strategy="quantile")   # Healthy probability
    plt.plot(mp, fr, marker="o", label=lab)
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("Predicted P(Healthy)"); plt.ylabel("Observed fraction Healthy")
plt.title("Reliability diagram (Healthy class)"); plt.legend(); plt.grid(True)
save_fig("fig_calibration", plt)

# ROC / PR curves (repeat 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for m, lab in [("svm", "DenseNet->SVM"), ("fnn", "SIFT+GLCM->FNN"), ("stack_lr", "Stacked LR"), ("stack_rf", "Stacked RF")]:
    p = P[m]["Original"][0]
    fpr, tpr, _ = roc_curve(y, p); axes[0].plot(fpr, tpr, label=lab)
    pr, rc, _ = precision_recall_curve(1 - y, 1 - p); axes[1].plot(rc, pr, label=lab)
axes[0].plot([0, 1], [0, 1], "k--"); axes[0].set_xlabel("1 - specificity"); axes[0].set_ylabel("Sensitivity (fracture)")
axes[0].set_title("ROC"); axes[0].legend(); axes[0].grid(True)
axes[1].axhline((y == 0).mean(), color="k", ls="--"); axes[1].set_xlabel("Recall (Healthy)")
axes[1].set_ylabel("Precision (Healthy)"); axes[1].set_title("Precision-recall, Healthy = positive")
axes[1].legend(); axes[1].grid(True)
save_fig("fig_roc_pr", plt)

# sensitivity at fixed specificity (descriptive, from pooled ROC)
log_section("SENSITIVITY AT FIXED SPECIFICITY (read from pooled ROC, repeat 1; descriptive)")
for m, lab in [("svm", "DenseNet->SVM"), ("fnn", "SIFT+GLCM->FNN"), ("stack_lr", "Stacked LR")]:
    fpr, tpr, _ = roc_curve(y, P[m]["Original"][0])
    log(f"{lab:<18}" + "  ".join(f"sens@spec{int(s * 100)}={tpr[fpr <= 1 - s].max():.3f}" for s in (0.90, 0.95)))

log_section("PER-FRACTURE-TYPE SENSITIVITY (repeat 1; Clopper-Pearson CI)")
log(f"{'type':<24}{'n':>5}{'SVM':>8}{'FNN':>8}{'StackLR':>9}   StackLR 95% CI")
type_rows = []
for c in sorted(FRACTURE_CLASSES):
    ii = np.array([i for i in range(N) if c in raw[i] and y[i] == 1])
    if len(ii) == 0:
        continue
    s = {m: float((P[m]["Original"][0][ii] >= 0.5).mean()) for m in ["svm", "fnn", "stack_lr"]}
    k_ = int(round(s["stack_lr"] * len(ii)))
    lo, hi = cp_ci(k_, len(ii))
    log(f"{CLASS_NAMES[c]:<24}{len(ii):>5}{s['svm']:>8.3f}{s['fnn']:>8.3f}{s['stack_lr']:>9.3f}   [{lo:.3f}, {hi:.3f}]")
    type_rows.append([CLASS_NAMES[c], len(ii), s["svm"], s["fnn"], s["stack_lr"]])
with open(os.path.join(RESULTS_DIR, "table_per_type.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["type", "n", "sens_svm", "sens_fnn", "sens_stack_lr"]); w.writerows(type_rows)

log_section("PERFORMANCE BY ORIGINAL FOLDER (train folder contains the augmented copies)")
for s_ in np.unique(split):
    mm = split == s_
    for m in ["svm", "stack_lr"]:
        q = metrics_from(y[mm], P[m]["Original"][0][mm] >= 0.5, P[m]["Original"][0][mm])
        log(f"  {s_:<6} {m:<9} n={mm.sum():<5} acc={q['acc']:.4f} sens={q['sens']:.4f} spec={q['spec']:.4f}")

log_section("LEAKAGE DEMONSTRATION (DenseNet->SVM only, 5-fold, pooled)")
Xdn = FEATS["Original"][0]
for name, grouped in [("ungrouped (image-level split)", False), ("grouped (source-level split)", True)]:
    spl = (StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xdn, y, groups) if grouped
           else StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xdn, y))
    pred = np.zeros(N, int); sc_ = np.zeros(N)
    for tr, te in spl:
        s_ = StandardScaler().fit(Xdn[tr])
        clf = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=SEED).fit(s_.transform(Xdn[tr]), y[tr])
        pred[te] = clf.predict(s_.transform(Xdn[te])); sc_[te] = clf.decision_function(s_.transform(Xdn[te]))
    q = metrics_from(y, pred, sc_)
    log(f"  {name:<32} acc={q['acc']:.4f} sens={q['sens']:.4f} spec={q['spec']:.4f} balAcc={q['bal_acc']:.4f} AUC={q['auc']:.4f}")
log("  A big gap between the two rows = leakage between augmented copies.")

log_section("FNN EPOCHS (early stopping on grouped inner validation; replaces the 5-vs-10 epoch table)")
ep = np.array(EPOCHS)
log(f"epochs chosen over {len(ep)} FNN fits: median={np.median(ep):.0f} min={ep.min()} max={ep.max()}")

log_section("COMPUTATIONAL COST")
from densenet_extractor import extract_densenet_from_arrays
sample = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths[:min(N, 64)]]
t1 = time.perf_counter(); extract_densenet_from_arrays(sample)
t_dn_b = (time.perf_counter() - t1) / len(sample) * 1000
t1 = time.perf_counter(); extract_densenet_from_arrays(sample[:16], batch_size=1)
t_dn_1 = (time.perf_counter() - t1) / 16 * 1000
t1 = time.perf_counter(); extract_sift_glcm_from_arrays(sample)
t_sg = (time.perf_counter() - t1) / len(sample) * 1000
log(f"DenseNet121 feature extraction : {t_dn_b:.1f} ms/image (batched), {t_dn_1:.1f} ms/image (single image)")
log(f"SIFT+GLCM feature extraction   : {t_sg:.1f} ms/image")
log(f"5-model SVM ensemble inference : {TIMING['svm_ens_ms']:.3f} ms/image (features precomputed)")
log(f"5-model FNN ensemble inference : {TIMING['fnn_ens_ms']:.3f} ms/image")
log(f"meta-classifier inference      : {TIMING['meta_ms']:.4f} ms/image")
log(f"END-TO-END hybrid  ~ {t_dn_b + t_sg + TIMING['svm_ens_ms'] + TIMING['fnn_ens_ms'] + TIMING['meta_ms']:.1f} ms/image;"
    f"  DenseNet->SVM alone ~ {t_dn_b + TIMING['svm_ens_ms'] / 5:.1f} ms/image")
log(f"FNN parameters={TIMING['fnn_params']:,}  support vectors (all calibration SVMs)={TIMING['n_support']}")

# =========================================================================== projections
if MAKE_PROJECTIONS:
    log_section("FEATURE PROJECTIONS (descriptive only; fitted on all images)")
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    try:
        import umap
    except Exception:
        umap = None
    for fname, X_, ttl in [("dn", FEATS["Original"][0], "DenseNet121"), ("sg", FEATS["Original"][1], "SIFT+GLCM")]:
        Xz = StandardScaler().fit_transform(X_)
        for mth in ["pca", "tsne", "umap"]:
            if mth == "umap" and umap is None:
                continue
            Z = (PCA(2).fit_transform(Xz) if mth == "pca" else
                 TSNE(2, perplexity=30, random_state=SEED).fit_transform(Xz) if mth == "tsne" else
                 umap.UMAP(n_components=2, random_state=SEED).fit_transform(Xz))
            plt.figure(figsize=(6, 5))
            plt.scatter(Z[y == 1, 0], Z[y == 1, 1], c="red", s=8, alpha=0.4, label="Fracture")
            plt.scatter(Z[y == 0, 0], Z[y == 0, 1], c="blue", s=14, alpha=0.9, label="Healthy")
            plt.title(f"{ttl} features ({mth.upper()})"); plt.legend(); plt.grid(True)
            save_fig(f"fig_proj_{fname}_{mth}", plt)

log_section("DONE - paste results/summary.txt back")