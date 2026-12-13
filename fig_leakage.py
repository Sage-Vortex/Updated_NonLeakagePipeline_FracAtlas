"""
fig_leakage.py  (NEW FILE)  ->  figure for Section 4.2 (effect of the splitting rule)

Same model and protocol as the 'LEAKAGE DEMONSTRATION' in main_pipeline.py (frozen DenseNet121 features,
in-fold StandardScaler, RBF-SVM C=1 balanced, 5 folds, seed 42), so the numbers equal Table 4.
Left: ROC curves, image-level vs source-level folds.  Right: sensitivity / specificity / balanced accuracy.
Run:  python fig_leakage.py     (uses the feature cache; SMOKE=1 for the quick test)
Output: results/fig_leakage.png and .pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_curve

from common import SEED, load_records, unpack, build_groups, smoke_subset, get_features, metrics_from, log, log_section, save_fig

recs, _ = load_records()
paths, y, split, raw = unpack(recs)
groups, _ = build_groups(paths, y)
if os.environ.get("SMOKE") == "1":
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]
X = get_features(paths, "Original", "dn")
N = len(y)

COL = {"Image-level split": "#D55E00", "Source-level split": "#0072B2"}
res = {}
for name, grouped in [("Image-level split", False), ("Source-level split", True)]:
    spl = (StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups) if grouped
           else StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    pred = np.zeros(N, int); sc = np.zeros(N)
    for tr, te in spl:
        s = StandardScaler().fit(X[tr])
        clf = SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=SEED).fit(s.transform(X[tr]), y[tr])
        pred[te] = clf.predict(s.transform(X[te])); sc[te] = clf.decision_function(s.transform(X[te]))
    res[name] = (metrics_from(y, pred, sc), sc)

log_section("FIGURE 4.2 NUMBERS (must equal Table 4)")
for n, (m, _) in res.items():
    log(f"{n:<20} acc={m['acc']:.3f} sens={m['sens']:.3f} spec={m['spec']:.3f} balAcc={m['bal_acc']:.3f} AUC={m['auc']:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
for n, (m, sc) in res.items():
    f, t, _ = roc_curve(y, sc)
    ax[0].plot(f, t, lw=2.2, color=COL[n], label=f"{n} (AUC {m['auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
ax[0].set_xlabel("1 - specificity (Healthy images called fracture)"); ax[0].set_ylabel("Sensitivity (fracture)")
ax[0].set_title("ROC of the same DenseNet121-SVM"); ax[0].legend(loc="lower right"); ax[0].grid(True, alpha=.3)
metrics = [("sens", "Sensitivity"), ("spec", "Specificity"), ("bal_acc", "Balanced accuracy")]
x = np.arange(len(metrics)); w = 0.36
for i, (n, (m, _)) in enumerate(res.items()):
    vals = [m[k] for k, _ in metrics]
    b = ax[1].bar(x + (i - .5) * w, vals, w, color=COL[n], edgecolor="black", label=n)
    for xi, v in zip(x + (i - .5) * w, vals):
        ax[1].text(xi, v + .015, f"{v:.2f}", ha="center", fontsize=9)
ax[1].set_xticks(x); ax[1].set_xticklabels([l for _, l in metrics]); ax[1].set_ylim(0, 1.12)
ax[1].set_title("Operating-point metrics (default SVM threshold)"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False); ax[1].grid(True, axis="y", alpha=.3)
save_fig("fig_leakage", plt)
log("saved results/fig_leakage.png")
