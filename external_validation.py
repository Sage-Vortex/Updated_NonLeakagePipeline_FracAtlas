"""
external_validation.py  (NEW FILE)

Zero-shot external validation. The pipeline is trained on ALL HBFMID images (grouped inner
folds for stacking) and then applied, with NO retraining and NO threshold change, to an
independent fracture / non-fracture set.

Usage (run from the folder that contains the 'Fracatlas' folder, e.g. BoneFracture):
    python external_validation.py
uses  Fracatlas/images/Fractured  and  Fracatlas/images/Non_fractured  by default.
To use other folders (sub-folders are searched recursively):
    python external_validation.py --fractured "D:/X/Fractured" --normal "D:/X/Normal"
--limit N caps the number of images per class (0 = all).

Reports: near-duplicate check against HBFMID, sens/spec with exact CIs, AUC/PR-AUC with
cluster-bootstrap CIs, calibration, majority baseline. A drop versus the internal result is
a FINDING (distribution shift), not a failure - report it.
"""
import os
import argparse
import glob
import numpy as np

from common import (SEED, DEFAULT_FNN_CFG, load_records, unpack, build_groups, smoke_subset, get_features,
                    StackedHybrid, metrics_dict, cp_ci, make_boot_indices, ci_of, calibration_slope_intercept,
                    _phash_variants, _POP, log, log_section)

ap = argparse.ArgumentParser()
ap.add_argument("--fractured", default=os.path.join("Fracatlas", "images", "Fractured"))
ap.add_argument("--normal", default=os.path.join("Fracatlas", "images", "Non_fractured"))
ap.add_argument("--limit", type=int, default=0, help="max images per class (0 = all)")
ap.add_argument("--n_inner", type=int, default=5)
args = ap.parse_args()
SMOKE = os.environ.get("SMOKE") == "1"
FNN_CFG = dict(DEFAULT_FNN_CFG)
if SMOKE:
    FNN_CFG["max_epochs"] = 5
    args.n_inner = 3


def list_images(d, limit):
    if not os.path.isdir(d):
        raise SystemExit(f"Folder not found: {os.path.abspath(d)}\n"
                         "Run the script from the folder that contains 'Fracatlas', or pass "
                         "--fractured and --normal with the correct paths.")
    f = sorted(set(sum([glob.glob(os.path.join(d, "**", e), recursive=True)
                        for e in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")], [])))
    return f[:limit] if limit else f


# ----------------------------------------------------------------- internal training set
recs, rep = load_records()
paths, y, split, raw = unpack(recs)
groups, _ = build_groups(paths, y)
if SMOKE:
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]
log_section("EXTERNAL VALIDATION")
log(f"training on {len(y)} HBFMID images (fracture={int(y.sum())}, Healthy={int((y == 0).sum())})")

# ----------------------------------------------------------------- external data
fr, nm = list_images(args.fractured, args.limit), list_images(args.normal, args.limit)
ext_paths = fr + nm
ye = np.array([1] * len(fr) + [0] * len(nm))
log(f"external images: fractured={len(fr)} non-fractured={len(nm)}  prevalence={100 * ye.mean():.1f}% fractured  "
    f"majority-class baseline accuracy={100 * max(ye.mean(), 1 - ye.mean()):.1f}%")

# near-duplicate check external vs HBFMID
Ha = np.stack([_phash_variants(p) for p in ext_paths])
Hb = np.stack([_phash_variants(p) for p in paths])
dup = 0
for s in range(0, len(Ha), 500):
    best = np.full((min(500, len(Ha) - s), len(Hb)), 255, np.int32)
    for v in range(4):
        x = Ha[s:s + 500, 0, None, :] ^ Hb[None, :, v, :]
        best = np.minimum(best, _POP[x].sum(-1).astype(np.int32))
    dup += int((best.min(axis=1) <= 3).sum())
log(f"external images with a near-duplicate (pHash<=3) in HBFMID: {dup} of {len(ext_paths)}  (should be ~0)")

# ----------------------------------------------------------------- fit + predict
sm = StackedHybrid(SEED, args.n_inner, FNN_CFG).fit(
    get_features(paths, "Original", "dn"), get_features(paths, "Original", "sg"), y, groups)
log(f"internal Youden threshold for stacked LR (fixed, not re-tuned externally) = {sm.thr_lr:.3f}")
out = sm.predict(get_features(ext_paths, "Original", "dn"), get_features(ext_paths, "Original", "sg"))
eg, _ = build_groups(ext_paths, ye, use_phash=False)
boot = make_boot_indices(eg, 300 if SMOKE else 1000, SEED)

log("\nmodel / threshold               acc    sens [95% CI]          spec [95% CI]          balAcc   MCC    AUC [95% CI]       PR-AUC(frac) PR-AUC(Healthy)")
for name, key, thr in [("DenseNet121 -> SVM", "svm", 0.5), ("SIFT+GLCM -> FNN", "fnn", 0.5),
                       ("Stacked LR @0.5", "stack_lr", 0.5), ("Stacked LR @internal Youden", "stack_lr", sm.thr_lr),
                       ("Stacked RF @0.5", "stack_rf", 0.5)]:
    p = out[key]
    m = metrics_dict(ye, p, thr)
    s_ci = cp_ci(m["tp"], m["tp"] + m["fn"]); sp_ci = cp_ci(m["tn"], m["tn"] + m["fp"])
    aucs = []
    for ix in boot:
        if len(np.unique(ye[ix])) == 2:
            aucs.append(metrics_dict(ye[ix], p[ix], thr)["auc"])
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    log(f"{name:<30}{m['acc']:>6.3f}  {m['sens']:.3f} [{s_ci[0]:.3f},{s_ci[1]:.3f}]   {m['spec']:.3f} [{sp_ci[0]:.3f},{sp_ci[1]:.3f}]"
        f"   {m['bal_acc']:.3f}  {m['mcc']:.3f}  {m['auc']:.3f} [{lo:.3f},{hi:.3f}]  {m['pr_auc_fracture']:.3f}   {m['pr_auc_healthy']:.3f}")
for lab, key in [("DenseNet->SVM", "svm"), ("SIFT+GLCM->FNN", "fnn"), ("Stacked LR", "stack_lr")]:
    sl, ic = calibration_slope_intercept(ye, out[key])
    log(f"calibration {lab:<16} Brier={np.mean((out[key] - ye) ** 2):.4f} slope={sl:.3f} intercept={ic:+.3f}")
log("Compare with the internal pooled-OOF results. External prevalence differs from HBFMID, so also read AUC / PR-AUC.")

# ----------------------------------------------------------------- ROC figure (Section 4.7)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from common import save_fig
plt.figure(figsize=(5.6, 5.2))
for lab, key, col in [("DenseNet121-SVM", "svm", "#0072B2"), ("SIFT+GLCM-FNN", "fnn", "#E69F00"),
                      ("Stacked LR", "stack_lr", "#009E73"), ("Stacked RF", "stack_rf", "#CC79A7")]:
    f_, t_, _ = roc_curve(ye, out[key])
    plt.plot(f_, t_, lw=2, color=col, label=f"{lab} (AUC {metrics_dict(ye, out[key])['auc']:.2f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
plt.xlabel("1 - specificity"); plt.ylabel("Sensitivity (fracture)")
plt.title("Zero-shot ROC on FracAtlas (models trained on HBFMID)"); plt.legend(loc="lower right", fontsize=9); plt.grid(True, alpha=.3)
save_fig("fig_external_roc", plt)
log("saved results/fig_external_roc.png")
