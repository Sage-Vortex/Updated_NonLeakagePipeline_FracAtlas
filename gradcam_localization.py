"""
gradcam_localization.py  (NEW FILE)

Image-level explanation of the DenseNet121 branch + a quantitative check against the
annotated fracture boxes (Reviewers 2 and 4: SHAP on a 2-number meta-vector is not an
image explanation).

How it works
  DenseNet121 (frozen) -> last feature map A (7x7x1024) -> global average pooling -> 1024-d.
  A linear probe (logistic regression on the standardised 1024-d features) is trained
  with grouped CV. For a GAP + linear head, Grad-CAM reduces EXACTLY to CAM:
        logit = mean_xy [ sum_k w_k A_k(x,y) ] + b   ->   CAM(x,y) = sum_k w_k A_k(x,y)
  (w are the probe weights mapped back through the standardiser). Positive CAM = evidence
  for 'fracture'. CAMs are computed only for held-out images of each fold.
  NOTE: this explains a linear probe on the frozen features, a surrogate of the SVM,
  not the SVM itself - say so in the paper.

Localisation metrics on held-out FRACTURE images with annotated boxes:
  * energy inside box / box area  (enrichment; 1.0 = no better than uniform)
  * pointing game: is the CAM maximum inside a box?
  * pixel-wise AUC of the CAM against the box mask
Run:  python gradcam_localization.py     (SMOKE=1 for a quick test)
Output: results/summary.txt (appended), results/fig_cam_examples.png, results/table_cam.csv
"""
import os
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from tensorflow.keras.applications.densenet import preprocess_input

from common import (SEED, RESULTS_DIR, CLASS_NAMES, load_records, unpack, build_groups, smoke_subset,
                    get_features, make_boot_indices, log, log_section, save_fig)
from densenet_extractor import base_model, prep_gray_for_densenet

SMOKE = os.environ.get("SMOKE") == "1"
N_FOLDS = 3 if SMOKE else 5
N_BOOT = 200 if SMOKE else 1000

cam_model = tf.keras.Model(base_model.input, base_model.get_layer("relu").output)   # (B,7,7,1024)


def parse_boxes(label_path):
    """YOLO boxes 'cls cx cy w h' (normalised). Polygons (cls x1 y1 x2 y2 ...) -> their bounding box."""
    boxes = []
    with open(label_path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            v = [float(t) for t in p[1:]]
            if len(v) == 4:
                cx, cy, w, h = v
            else:
                xs, ys = v[0::2], v[1::2]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            boxes.append((int(float(p[0])), cx, cy, w, h))
    return boxes


def box_mask(boxes, size=224):
    m = np.zeros((size, size), bool)
    for _, cx, cy, w, h in boxes:
        x1, x2 = int(round((cx - w / 2) * size)), int(round((cx + w / 2) * size))
        y1, y2 = int(round((cy - h / 2) * size)), int(round((cy + h / 2) * size))
        m[max(0, y1):min(size, y2), max(0, x1):min(size, x2)] = True
    return m


def feature_maps(gray_list, bs=8):
    out = []
    for i in range(0, len(gray_list), bs):
        b = preprocess_input(np.stack([prep_gray_for_densenet(g) for g in gray_list[i:i + bs]]))
        out.append(cam_model(b, training=False).numpy())
    return np.concatenate(out)


recs, rep = load_records()
paths, y, split, raw = unpack(recs)
groups, _ = build_groups(paths, y)
if SMOKE:
    idx = smoke_subset(y, groups)
    recs = [recs[i] for i in idx]
    paths = [paths[i] for i in idx]; y = y[idx]; groups = groups[idx]
N = len(y)
Xdn = get_features(paths, "Original", "dn")

log_section("CAM LOCALISATION vs ANNOTATED BOXES (linear probe on frozen DenseNet121)")
res, examples = [], []
oof_probe = np.zeros(N)
for k, (tr, te) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(Xdn, y, groups)):
    sc = StandardScaler().fit(Xdn[tr])
    probe = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit(sc.transform(Xdn[tr]), y[tr])
    oof_probe[te] = probe.predict_proba(sc.transform(Xdn[te]))[:, 1]
    w_eff = probe.coef_[0] / sc.scale_                       # weights on raw GAP features
    cand = [i for i in te if y[i] == 1 and os.path.exists(recs[i]["label_path"])]
    for s in range(0, len(cand), 16):
        chunk = cand[s:s + 16]
        grays = [cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE) for i in chunk]
        A = feature_maps(grays)
        for j, i in enumerate(chunk):
            boxes = [b for b in parse_boxes(recs[i]["label_path"]) if b[0] in CLASS_NAMES and b[0] != 2]
            mask = box_mask(boxes)
            if mask.sum() == 0:
                continue
            cam = cv2.resize((A[j] @ w_eff).astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
            pos = np.maximum(cam, 0)
            area = float(mask.mean())
            energy = float(pos[mask].sum() / pos.sum()) if pos.sum() > 0 else np.nan
            pix_auc = roc_auc_score(mask.ravel(), cam.ravel()) if 0 < area < 1 else np.nan
            res.append(dict(i=i, group=groups[i], area=area, energy=energy,
                            enrich=energy / area if area > 0 else np.nan,
                            hit=bool(mask[np.unravel_index(np.argmax(cam), cam.shape)]), pix_auc=pix_auc))
            if len(examples) < 400:
                examples.append((i, cam, mask))
log(f"probe out-of-fold AUC (fracture vs Healthy) = {roc_auc_score(y, oof_probe):.4f}  (the probe must be a decent surrogate)")
log(f"fracture images with usable boxes evaluated: {len(res)}")


def boot_mean(vals, grp, n_boot=N_BOOT, seed=SEED):
    vals = np.asarray(vals, float)
    b = make_boot_indices(np.asarray(grp), n_boot, seed)
    m = [np.nanmean(vals[ix]) for ix in b]
    return float(np.nanmean(vals)), tuple(np.nanpercentile(m, [2.5, 97.5]))


grp = [r_["group"] for r_ in res]
rows = []
for key, lab, chance in [("energy", "CAM energy inside box", float(np.mean([r_["area"] for r_ in res]))),
                         ("enrich", "enrichment (energy / box area)", 1.0),
                         ("hit", "pointing game (max inside box)", float(np.mean([r_["area"] for r_ in res]))),
                         ("pix_auc", "pixel-wise AUC vs box mask", 0.5)]:
    m, (lo, hi) = boot_mean([float(r_[key]) for r_ in res], grp)
    log(f"{lab:<34} {m:.3f} [{lo:.3f}, {hi:.3f}]   chance ~ {chance:.3f}")
    rows.append([lab, m, lo, hi, chance])
log(f"mean box area fraction = {np.mean([r_['area'] for r_ in res]):.3f}  "
    "(large boxes make 'energy inside box' easy; rely on enrichment and pixel AUC)")
with open(os.path.join(RESULTS_DIR, "table_cam.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["metric", "mean", "lo", "hi", "chance"]); w.writerows(rows)

rng = np.random.default_rng(SEED)
pick = rng.choice(len(examples), size=min(8, len(examples)), replace=False)
fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
for ax, p in zip(axes.ravel(), pick):
    i, cam, mask = examples[p]
    g = cv2.resize(cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE), (224, 224))
    c = np.maximum(cam, 0); c = c / (c.max() + 1e-8)
    ax.imshow(g, cmap="gray"); ax.imshow(c, cmap="jet", alpha=0.4)
    ys, xs = np.where(mask)
    ax.add_patch(plt.Rectangle((xs.min(), ys.min()), xs.max() - xs.min(), ys.max() - ys.min(),
                               fill=False, ec="lime", lw=2))
    ax.set_title(f"{os.path.basename(paths[i])[:22]}", fontsize=7); ax.axis("off")
plt.suptitle("CAM of the DenseNet121 linear probe (jet) vs annotated box (green)")
save_fig("fig_cam_examples", plt)
log("Saved results/fig_cam_examples.png")
