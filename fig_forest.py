"""
fig_forest.py  (NEW FILE)  ->  figure for Section 4.4 (does fusion add value?)

Forest plot of the change in AUC relative to DenseNet121 -> SVM for every ablation variant, with the 95%
cluster-bootstrap intervals from Table 9. Values are typed in from Table 9 (frozen results). If you re-run
ablation_study.py, update ROWS from its 'DIFFERENCES vs DenseNet121 -> SVM' block (auc= column).
Run: python fig_forest.py      Output: results/fig_forest_auc.png and .pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import save_fig

# (label, delta AUC, lo, hi, group)   groups: h = handcrafted variants, s = branch swaps, f = fusion
ROWS = [
 ("SIFT only -> FNN",                  -0.066, -0.254, +0.111, "h"),
 ("GLCM only -> FNN",                  -0.068, -0.249, +0.145, "h"),
 ("SIFT+GLCM -> FNN",                  -0.032, -0.230, +0.155, "h"),
 ("SIFT+GLCM, no blur -> FNN",         -0.093, -0.277, +0.092, "h"),
 ("SIFT+GLCM, no scaling -> FNN",      -0.056, -0.201, +0.117, "h"),
 ("SIFT+GLCM -> SVM (swap)",           -0.086, -0.308, +0.146, "s"),
 ("DenseNet121 -> FNN (swap)",         -0.036, -0.117, +0.043, "s"),
 ("Probability averaging",             -0.003, -0.164, +0.172, "f"),
 ("Weighted averaging",                -0.028, -0.120, +0.068, "f"),
 ("Feature concatenation -> SVM",      -0.022, -0.053, +0.006, "f"),
 ("Stacking, logistic regression",     -0.173, -0.353, +0.012, "f"),
 ("Stacking, random forest",           -0.209, -0.325, -0.083, "f"),
]
COL = {"h": "#E69F00", "s": "#7F7F7F", "f": "#009E73"}
fig, ax = plt.subplots(figsize=(8.6, 5.6))
for i, (lab, d, lo, hi, g) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    ax.plot([lo, hi], [y, y], color=COL[g], lw=2.4)
    ax.plot(d, y, "o", color=COL[g], ms=7, mec="black")
ax.axvline(0, color="black", lw=1.2)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS][::-1])
ax.set_xlabel("Change in AUC relative to DenseNet121 -> SVM  (95% cluster-bootstrap interval)")
ax.set_title("No variant clearly improves on the deep branch alone")
ax.grid(True, axis="x", alpha=.3)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], color=COL["h"], lw=3, label="Handcrafted branch variants"),
                   Line2D([0], [0], color=COL["s"], lw=3, label="Branch swaps"),
                   Line2D([0], [0], color=COL["f"], lw=3, label="Fusion")], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9, frameon=False)
save_fig("fig_forest_auc", plt)
print("saved results/fig_forest_auc.png")
