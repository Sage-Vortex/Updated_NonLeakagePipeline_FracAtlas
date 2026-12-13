"""
shortcut_audit.py  (NEW FILE - RUN THIS FIRST)

Answers three questions before you trust any number:
  1. Are there augmented / duplicate copies?  (source groups, near-duplicate hashes)
  2. How is the dataset really composed?      (counts per split / class / group)
  3. Can the label be predicted WITHOUT looking at the fracture?
     (image size, file size, brightness, tiny 8x8 thumbnail -> grouped CV AUC)

Run:   python shortcut_audit.py          (add  SMOKE=1  for a quick test)
Output: results/summary.txt, results/audit_contact_sheet.png, results/audit_groups.csv
Paste results/summary.txt back to me.
"""
import os
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (SEED, CLASS_NAMES, FRACTURE_CLASSES, load_records, unpack, build_groups,
                    phash_matrix, smoke_subset, log, log_section, save_fig)

SMOKE = os.environ.get("SMOKE") == "1"
os.makedirs("results", exist_ok=True)
open(os.path.join("results", "summary.txt"), "w").close()      # fresh summary; later scripts append

# ------------------------------------------------------------------ 1. labels
log_section("LABEL DERIVATION AUDIT")
recs, rep = load_records()
for split, c in rep.items():
    log(f"{split}: found={c['found']} kept={c['kept']} missing_label={c['missing_label']} "
        f"empty_label={c['empty_label']} mixed(Healthy+fracture boxes)={c['mixed']} unmapped={c['unmapped']}")
    for e in c["empty_files"][:10]:
        log("   empty-label image (inspect it!):", e)
paths, y, split, raw = unpack(recs)
log(f"TOTAL images={len(y)}  fracture={int(y.sum())}  Healthy={int((y == 0).sum())}  "
    f"Healthy prevalence={100 * (y == 0).mean():.2f}%  majority-class baseline accuracy={100 * max(y.mean(), 1 - y.mean()):.2f}%")
for s in np.unique(split):
    m = split == s
    log(f"  {s}: n={m.sum()} fracture={int(y[m].sum())} Healthy={int((y[m] == 0).sum())}")
log("Images per raw class (an image with several box types counts in each):")
for c in sorted(CLASS_NAMES):
    log(f"   {c} {CLASS_NAMES[c]:<22} {sum(c in r for r in raw)}")

# ------------------------------------------------------------------ 2. groups / duplicates
log_section("SOURCE-IMAGE GROUPING / DUPLICATE AUDIT")
groups, info = build_groups(paths, y)
for k, v in info.items():
    log(f"  {k}: {v}")
log("  (If n_filename_sources << n_images the train folder contains augmented copies of the same")
log("   radiograph; image-level splitting would put siblings in both train and test.)")
D = phash_matrix(paths)
iu = np.triu_indices(len(paths), 1)
for t in (0, 3, 5, 8):
    log(f"  image pairs with perceptual-hash distance <= {t}: {int((D[iu] <= t).sum())}")
# cross-split duplicates (train folder vs valid folder)
tr = np.where(split == "train")[0]; va = np.where(split == "valid")[0]
if len(tr) and len(va):
    cross = int((D[np.ix_(va, tr)].min(axis=1) <= 3).sum())
    log(f"  valid-folder images with a near-duplicate (<=3) in the train folder: {cross} of {len(va)}")
with open(os.path.join("results", "audit_groups.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["path", "split", "label", "group"])
    for p, s, l, g in zip(paths, split, y, groups):
        w.writerow([p, s, int(l), int(g)])

if SMOKE:
    idx = smoke_subset(y, groups)
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]; split = split[idx]

# ------------------------------------------------------------------ 3. shortcut audit
log_section("SHORTCUT AUDIT (can the label be predicted without the fracture?)")
meta, thumbs = [], []
for p in paths:
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    meta.append([w, h, w / h, os.path.getsize(p), g.mean(), g.std(), np.percentile(g, 5), np.percentile(g, 95)])
    thumbs.append(cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA).flatten() / 255.0)
meta, thumbs = np.array(meta, float), np.array(thumbs)
names = ["width", "height", "aspect", "filesize", "mean", "std", "p5", "p95"]
log(f"{'feature':<10}{'mean (Healthy)':>16}{'mean (fracture)':>18}")
for j, nm in enumerate(names):
    log(f"{nm:<10}{meta[y == 0, j].mean():>16.2f}{meta[y == 1, j].mean():>18.2f}")

cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
splits = list(cv.split(meta, y, groups))
def cv_auc(X, clf):
    p = cross_val_predict(clf, X, y, cv=splits, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)
auc_meta = cv_auc(meta, RandomForestClassifier(300, random_state=SEED, class_weight="balanced"))
auc_thumb = cv_auc(thumbs, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")))
log(f"Grouped-CV AUC from image size / file size / brightness only : {auc_meta:.3f}")
log(f"Grouped-CV AUC from an 8x8 thumbnail only (64 numbers)       : {auc_thumb:.3f}")
log("Interpretation: ~0.5 = no shortcut.  > ~0.85 = the label is largely recoverable from")
log("acquisition/appearance cues; a near-perfect DenseNet score would then NOT prove fracture detection.")

# ------------------------------------------------------------------ contact sheet
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(4, 8, figsize=(16, 8.5))
for row, (lab, title) in enumerate([(0, "Healthy"), (0, "Healthy"), (1, "Fracture"), (1, "Fracture")]):
    pool = np.where(y == lab)[0]
    pick = rng.choice(pool, size=min(8, len(pool)), replace=False)
    for col in range(8):
        ax = axes[row, col]; ax.axis("off")
        if col < len(pick):
            ax.imshow(cv2.imread(paths[pick[col]], cv2.IMREAD_GRAYSCALE), cmap="gray")
            ax.set_title(f"{title} | {split[pick[col]]}", fontsize=7)
save_fig("audit_contact_sheet", plt)
log("Saved results/audit_contact_sheet.png  -> LOOK at it: do Healthy and fracture images")
log("look like the same kind of radiograph (same body parts, same view, same source)?")
