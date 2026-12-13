import os
import random
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict

# ─── Global seeds (#10 — reproducibility) ────────────────────────────────────
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

import cv2
import umap
from scipy.stats import ttest_rel, wilcoxon
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, recall_score, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

from densenet_extractor import extract_densenet_features
from sift_glcm_extractor import extract_sift_glcm_features


# ─── Constants ────────────────────────────────────────────────────────────────
N_OUTER_FOLDS = 10   # changed from 5 (#6 — stronger statistical power)
N_INNER_FOLDS = 5    # inner folds used only for OOF prediction generation


# ─── Perturbation functions (unchanged) ──────────────────────────────────────
def add_noise(img, rng, std=25):
    noise = rng.normal(0, std, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)

def add_blur(img, rng=None, k=5):
    return cv2.GaussianBlur(img, (k, k), 0)

def change_contrast(img, rng=None, alpha=0.7):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=0)

def reduce_resolution(img, rng=None, scale=0.5):
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    return cv2.resize(small, (w, h))

def create_corrupted_dataset(image_paths, transform_fn, suffix):
    temp_dir = f"temp_{suffix}"
    os.makedirs(temp_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)          # fresh, fixed RNG per corruption
    new_paths = []
    for path in image_paths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img_corrupt = transform_fn(img, rng)
        new_path = os.path.join(temp_dir, os.path.splitext(os.path.basename(path))[0] + ".png")
        cv2.imwrite(new_path, img_corrupt)
        new_paths.append(new_path)
    return new_paths


# ─── Helper functions ─────────────────────────────────────────────────────────
def print_metrics(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"\n{name}")
    print(f"  Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"  Recall   : {tp / (tp + fn):.4f}")
    print(f"  TP={tp}  FN={fn}  FP={fp}  TN={tn}")

def mean_ci(scores):
    mean = np.mean(scores)
    ci   = 1.96 * np.std(scores, ddof=1) / np.sqrt(len(scores))
    return mean, ci

def project_2d(X, method="pca"):
    if method == "pca":
        return PCA(n_components=2).fit_transform(X)
    if method == "tsne":
        return TSNE(n_components=2, perplexity=30, random_state=SEED).fit_transform(X)
    if method == "umap":
        return umap.UMAP(n_components=2, random_state=SEED).fit_transform(X)

def plot_projection(X_2d, y, title):
    plt.figure(figsize=(6, 5))
    plt.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1], c='blue', label='Non-fracture', alpha=0.6)
    plt.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1], c='red',  label='Fracture',     alpha=0.6)
    plt.title(title); plt.legend(); plt.grid(True); plt.show()

def build_fnn(input_dim, seed=SEED):
    tf.keras.utils.set_random_seed(seed)   # re-seeds init AND shuffle order on every build
    init = tf.keras.initializers.GlorotUniform(seed=seed)
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu',
              kernel_regularizer=tf.keras.regularizers.l2(1e-2),
              kernel_initializer=init),
        Dense(2, activation='softmax', kernel_initializer=init)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy')
    return model


# ─── Data loading ─────────────────────────────────────────────────────────────
# TODO: open the dataset's data.yaml and confirm what classes 8 and 9 are,
# then write the names in the paper's methods section.
# From data.yaml: 0 Comminuted, 1 Greenstick, 2 Healthy, 3 Linear,
# 4 Oblique Displaced, 5 Oblique, 6 Segmental, 7 Spiral,
# 8 Transverse Displaced, 9 Transverse
NONFRACTURE_CLASSES = {2}                          # Healthy
FRACTURE_CLASSES    = {0, 1, 3, 4, 5, 6, 7, 8, 9}  # all fracture types
def load_image_paths_and_labels(images_dir, labels_dir):
    image_paths, labels = [], []
    missing = empty = unmapped = 0
    for img_path in sorted(glob.glob(os.path.join(images_dir, "*.jpg"))):   # sorted → reproducible
        stem = os.path.splitext(os.path.basename(img_path))[0]
        label_file = os.path.join(labels_dir, stem + ".txt")
        if not os.path.exists(label_file):
            missing += 1
            continue
        with open(label_file) as f:
            classes = {int(l.split()[0]) for l in f if l.strip()}   # ALL boxes, not just the first
        if not classes:
            empty += 1
            continue
        if classes & FRACTURE_CLASSES:          # any fracture box → fracture
            label = 1
        elif classes & NONFRACTURE_CLASSES:
            label = 0
        else:
            unmapped += 1
            continue
        image_paths.append(img_path)
        labels.append(label)
    print(f"{images_dir}: kept={len(image_paths)} missing_label={missing} "
          f"empty_label={empty} other_class_dropped={unmapped}")
    return image_paths, labels

BASE = os.path.join("Human Bone Fractures Multi-modal Image Dataset (HBFMID)", "Bone Fractures Detection")
train_imgs, train_lbls = load_image_paths_and_labels(os.path.join(BASE, "train", "images"),
                                                      os.path.join(BASE, "train", "labels"))
valid_imgs, valid_lbls = load_image_paths_and_labels(os.path.join(BASE, "valid", "images"),
                                                      os.path.join(BASE, "valid", "labels"))

image_paths = train_imgs + valid_imgs
labels      = train_lbls + valid_lbls


# ─── Train / test split ───────────────────────────────────────────────────────
all_idx = np.arange(len(image_paths))
tr_idx, te_idx = train_test_split(all_idx, test_size=0.2, random_state=SEED,
                                   stratify=labels)

X_train_paths = [image_paths[i] for i in tr_idx]
X_test_paths  = [image_paths[i] for i in te_idx]
y_train_arr   = np.array([labels[i] for i in tr_idx])
y_test_arr    = np.array([labels[i] for i in te_idx])


# ─── Feature extraction (done ONCE for the entire dataset) ───────────────────
# Pre-extracting everything here avoids repeating expensive DenseNet inference
# inside the CV loop — features are then sliced by index.
print("Pre-extracting DenseNet features for all images...")
X_all_dn = extract_densenet_features([str(p) for p in image_paths])

print("Pre-extracting SIFT+GLCM features for all images...")
X_all_sg = extract_sift_glcm_features([str(p) for p in image_paths], apply_blur=False)

X_train_densenet = X_all_dn[tr_idx]
X_test_densenet  = X_all_dn[te_idx]
X_train_siftglcm = X_all_sg[tr_idx]
X_test_siftglcm  = X_all_sg[te_idx]

y_all = np.array(labels)


# ─── Class weights (#5 — address class imbalance / improve recall) ────────────
cw_arr        = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train_arr)
class_weight_dict = {0: float(cw_arr[0]), 1: float(cw_arr[1])}
print(f"\nClass weights: {class_weight_dict}")


# ─── Feature visualisation (unchanged) ────────────────────────────────────────
for method in ["pca", "tsne", "umap"]:
    plot_projection(project_2d(X_all_dn, method), y_all,
                    f"DenseNet Features ({method.upper()}) – Global Fracture Shape")

for method in ["pca", "tsne", "umap"]:
    plot_projection(project_2d(X_all_sg, method), y_all,
                    f"SIFT+GLCM Features ({method.upper()}) – Texture & Edge Patterns")

# ─── Fold-safe helpers: scaler is ALWAYS fit on the training part only ───────
def fit_svm(X, y):
    sc  = StandardScaler().fit(X)
    clf = SVC(kernel='rbf', C=1.0, probability=True,
              class_weight='balanced', random_state=SEED)
    clf.fit(sc.transform(X), y)
    return sc, clf

def fit_fnn(X, y, epochs=5):
    sc = StandardScaler().fit(X)
    cw_arr = compute_class_weight('balanced', classes=np.array([0, 1]), y=y)
    cw = {0: float(cw_arr[0]), 1: float(cw_arr[1])}
    model = build_fnn(X.shape[1])
    model.fit(sc.transform(X), to_categorical(y, 2),
              epochs=epochs, batch_size=2, verbose=0, class_weight=cw)
    return sc, model

def svm_p1(m, X):
    sc, clf = m
    return clf.predict_proba(sc.transform(X))[:, 1]

def fnn_p1(m, X):
    sc, model = m
    return model.predict(sc.transform(X), verbose=0)[:, 1]

def make_oof(X_dn, X_sg, y, epochs=5):
    """OOF meta-features (n,2) + the inner-fold models (kept for test-time use, fixes A9)."""
    inner = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), 2))
    inner_models = []
    for itr, iva in inner.split(X_dn, y):
        svm_m = fit_svm(X_dn[itr], y[itr])
        fnn_m = fit_fnn(X_sg[itr], y[itr], epochs)
        oof[iva, 0] = svm_p1(svm_m, X_dn[iva])
        oof[iva, 1] = fnn_p1(fnn_m, X_sg[iva])
        inner_models.append((svm_m, fnn_m))
    return oof, inner_models

def meta_features(inner_models, X_dn, X_sg):
    """Average the inner-fold models → same distribution as the OOF features (A9).
    Returns 2 columns: P(fracture) from SVM and from FNN (A10, no collinearity)."""
    s = np.mean([svm_p1(sm, X_dn) for sm, _ in inner_models], axis=0)
    f = np.mean([fnn_p1(fm, X_sg) for _, fm in inner_models], axis=0)
    return np.column_stack([s, f])

# ─── N_OUTER_FOLDS CV with OOF stacking (#4 fix, #6 fix) ─────────────────────
#
# THE FIX for data leakage (#4):
# Previously: meta-classifier was trained on svm.predict_proba(X_train) — i.e.
#   predictions of a model on the same data it was trained on. This inflates
#   meta-feature quality artificially.
# Now: out-of-fold (OOF) predictions are used. For each inner fold, the base
#   model is trained on the inner training split and predicts on the inner held-
#   out split. No model ever sees its own training data during prediction.
#
# CV runs ONLY on the 544-image development set; the 136 test images are untouched.
dev_dn, dev_sg, dev_y = X_train_densenet, X_train_siftglcm, y_train_arr

skf = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
acc_cnn, acc_sift, acc_stacked = [], [], []

for fold, (a, b) in enumerate(skf.split(dev_dn, dev_y)):
    print(f"\nRunning Fold {fold + 1}/{N_OUTER_FOLDS}")

    svm_m = fit_svm(dev_dn[a], dev_y[a])
    acc_cnn.append(accuracy_score(
        dev_y[b], svm_m[1].predict(svm_m[0].transform(dev_dn[b]))))

    fnn_m = fit_fnn(dev_sg[a], dev_y[a])
    acc_sift.append(accuracy_score(
        dev_y[b], (fnn_p1(fnn_m, dev_sg[b]) >= 0.5).astype(int)))

    oof, inner_models = make_oof(dev_dn[a], dev_sg[a], dev_y[a])
    meta = RandomForestClassifier(n_estimators=50, random_state=SEED).fit(oof, dev_y[a])
    acc_stacked.append(accuracy_score(
        dev_y[b], meta.predict(meta_features(inner_models, dev_dn[b], dev_sg[b]))))


# ─── Statistical tests (#6) ───────────────────────────────────────────────────
cnn_mean,   cnn_ci   = mean_ci(acc_cnn)
sift_mean,  sift_ci  = mean_ci(acc_sift)
stack_mean, stack_ci = mean_ci(acc_stacked)

t_cnn_vs_stack  = ttest_rel(acc_cnn,  acc_stacked)
t_sift_vs_stack = ttest_rel(acc_sift, acc_stacked)
w_cnn_vs_stack  = wilcoxon(acc_cnn,   acc_stacked)
w_sift_vs_stack = wilcoxon(acc_sift,  acc_stacked)


# ─── Main pipeline with OOF stacking (#4 fix) ─────────────────────────────────
print("\nBuilding main pipeline with leakage-free OOF stacking...")

# Step 1: OOF meta-features on the training set + inner models
stacked_train_oof, inner_main = make_oof(X_train_densenet, X_train_siftglcm, y_train_arr)

# Step 2: meta-classifiers
meta_rf = RandomForestClassifier(n_estimators=50, random_state=SEED)
meta_rf.fit(stacked_train_oof, y_train_arr)
meta_lr = LogisticRegression(max_iter=500, random_state=SEED)
meta_lr.fit(stacked_train_oof, y_train_arr)

# Step 3: full-train base models (used ONLY for the standalone SVM / FNN rows)
svm_scaler, svm_clf = fit_svm(X_train_densenet, y_train_arr)
fnn_scaler, fnn     = fit_fnn(X_train_siftglcm, y_train_arr)

# Step 4: test predictions (test set touched here for the first time)
stacked_test   = meta_features(inner_main, X_test_densenet, X_test_siftglcm)

svm_test_preds = svm_clf.predict(svm_scaler.transform(X_test_densenet))
fnn_preds_test = fnn.predict(fnn_scaler.transform(X_test_siftglcm), verbose=0)
fnn_test_preds = np.argmax(fnn_preds_test, axis=1)
final_preds_rf = meta_rf.predict(stacked_test)
final_preds_lr = meta_lr.predict(stacked_test)

svm_acc    = accuracy_score(y_test_arr, svm_test_preds)
svm_recall = recall_score(y_test_arr, svm_test_preds, pos_label=1)
fnn_acc    = accuracy_score(y_test_arr, fnn_test_preds)
fnn_recall = recall_score(y_test_arr, fnn_test_preds, pos_label=1)
rf_acc     = accuracy_score(y_test_arr, final_preds_rf)
rf_recall  = recall_score(y_test_arr, final_preds_rf, pos_label=1)
lr_acc     = accuracy_score(y_test_arr, final_preds_lr)
lr_recall  = recall_score(y_test_arr, final_preds_lr, pos_label=1)

# ─── Threshold tuning: chosen on TRAINING OOF only, then frozen ──────────────
# Nested OOF for the meta-RF so its scores aren't in-sample.
oof_meta_probs = cross_val_predict(
    RandomForestClassifier(n_estimators=50, random_state=SEED),
    stacked_train_oof, y_train_arr,
    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    method="predict_proba")[:, 1]

p, r, th = precision_recall_curve(y_train_arr, oof_meta_probs)
ok = np.where(p[:-1] >= 0.70)[0]
best_thresh = th[ok[np.argmax(r[:-1][ok])]] if len(ok) else 0.5
print(f"Threshold chosen on training OOF: {best_thresh:.3f}")

# Apply the frozen threshold to the test set
meta_rf_probs        = meta_rf.predict_proba(stacked_test)[:, 1]
final_preds_rf_tuned = (meta_rf_probs >= best_thresh).astype(int)
rf_acc_tuned    = accuracy_score(y_test_arr, final_preds_rf_tuned)
rf_recall_tuned = recall_score(y_test_arr, final_preds_rf_tuned, pos_label=1)


# ─── ROC / AUC (#5) ───────────────────────────────────────────────────────────
roc_auc     = roc_auc_score(y_test_arr, meta_rf_probs)
fpr, tpr, _ = roc_curve(y_test_arr, meta_rf_probs)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"Stacked RF  AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], 'k--', label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve — Stacked RF Meta-Classifier")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300); plt.show()

lr_probs = meta_lr.predict_proba(stacked_test)[:, 1]
auc_lr = roc_auc_score(y_test_arr, lr_probs)
fpr_lr, tpr_lr, _ = roc_curve(y_test_arr, lr_probs)

plt.figure(figsize=(6, 5))
plt.plot(fpr_lr, tpr_lr, label=f"Stacked LR  AUC = {auc_lr:.4f}")
plt.plot([0, 1], [0, 1], 'k--', label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve — Stacked LR Meta-Classifier")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("roc_curve_lr.png", dpi=300); plt.show()

print(f"ROC-AUC (Stacked LR): {auc_lr:.4f}")

# ─── Computational analysis (#9) ──────────────────────────────────────────────
n_test = len(X_test_paths)

t0 = time.perf_counter()
_ = meta_features(inner_main, X_test_densenet, X_test_siftglcm)
base_ms = (time.perf_counter() - t0) / n_test * 1000

t0 = time.perf_counter()
_ = meta_rf.predict(stacked_test)
meta_ms = (time.perf_counter() - t0) / n_test * 1000

print("\n===== Computational Analysis (#9) =====")
print(f"  Base models (5 SVM + 5 FNN ensemble): {base_ms:.3f} ms / image (features precomputed)")
print(f"  Meta inference : {meta_ms:.3f} ms / image")
print(f"  Total          : {base_ms + meta_ms:.3f} ms / image")
print(f"  FNN parameters : {fnn.count_params():,} (x{N_INNER_FOLDS} in ensemble)")
print(f"  RF  estimators : {meta_rf.n_estimators}")
print(f"  SVM support vectors (full-train model): {len(svm_clf.support_vectors_)}")


# ─── 5 vs 10 epochs: compared by CV on the DEV set only (test set not used) ──
results_epochs = {}
for epochs in [5, 10]:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    accs = []
    t0 = time.perf_counter()
    for a, b in cv.split(X_train_siftglcm, y_train_arr):
        m = fit_fnn(X_train_siftglcm[a], y_train_arr[a], epochs=epochs)
        accs.append(accuracy_score(y_train_arr[b], (fnn_p1(m, X_train_siftglcm[b]) >= 0.5).astype(int)))
    results_epochs[epochs] = {"acc": float(np.mean(accs)), "time": time.perf_counter() - t0}

# ─── Robustness evaluation ─────────────────────────────────────────────────────
corrupted_feats = {}   # cache so robustness and SHAP use the identical corrupted images

def get_features(paths):
    return (extract_densenet_features(paths),
            extract_sift_glcm_features(paths, apply_blur=False))

def evaluate_pipeline(X_dn, X_sg, y_true):
    acc_cnn_r  = accuracy_score(y_true, svm_clf.predict(svm_scaler.transform(X_dn)))
    sg_probs   = fnn.predict(fnn_scaler.transform(X_sg), verbose=0)
    acc_sift_r = accuracy_score(y_true, np.argmax(sg_probs, axis=1))
    stacked_r  = meta_features(inner_main, X_dn, X_sg)
    acc_stack_r = accuracy_score(y_true, meta_lr.predict(stacked_r))
    return acc_cnn_r, acc_sift_r, acc_stack_r

perturbations = {
    "Noise":         lambda img, rng: add_noise(img, rng, 25),
    "Blur":          lambda img, rng: add_blur(img, rng, 5),
    "LowContrast":   lambda img, rng: change_contrast(img, rng, 0.6),
    "LowResolution": lambda img, rng: reduce_resolution(img, rng, 0.5),
}

corrupted_feats["Original"] = (X_test_densenet, X_test_siftglcm)
robust_results = {"Original": evaluate_pipeline(X_test_densenet, X_test_siftglcm, y_test_arr)}
for name, fn in perturbations.items():
    print(f"Applying {name}...")
    paths = create_corrupted_dataset(X_test_paths, fn, name)
    corrupted_feats[name] = get_features(paths)
    robust_results[name] = evaluate_pipeline(*corrupted_feats[name], y_test_arr)


# ─── Plots ────────────────────────────────────────────────────────────────────
# Plot 1: RF vs LR
plt.figure(figsize=(6, 4))
plt.bar(["RandomForest", "LogReg"], [rf_acc, lr_acc], color=['skyblue', 'salmon'])
plt.title("Final Classifier: RF vs LR"); plt.ylabel("Accuracy"); plt.show()

# Plot 2: Individual vs Stacked
plt.figure(figsize=(6, 4))
plt.bar(["SIFT→FNN", "CNN→SVM", "Stacked"], [fnn_acc, svm_acc, rf_acc],
        color=['orange', 'green', 'blue'])
plt.title("SIFT→FNN vs CNN→SVM vs Stacked"); plt.ylabel("Accuracy"); plt.show()

# Plot 3: 5 vs 10 epochs
x = np.arange(2); w = 0.35
fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.bar(x - w/2, [results_epochs[5]["acc"],  results_epochs[10]["acc"]],  w, label='Accuracy')
ax1.bar(x + w/2, [results_epochs[5]["time"], results_epochs[10]["time"]], w, label='Time (s)')
ax1.set_xticks(x); ax1.set_xticklabels(["5 epochs", "10 epochs"])
ax1.set_title("5 vs 10 epochs: Accuracy & Time"); ax1.legend(); plt.show()

# Plot 4: Robustness
conditions = list(robust_results.keys())
plt.figure(figsize=(8, 5))
plt.plot(conditions, [robust_results[c][0] for c in conditions], marker='o', label="CNN→SVM")
plt.plot(conditions, [robust_results[c][1] for c in conditions], marker='o', label="SIFT→FNN")
plt.plot(conditions, [robust_results[c][2] for c in conditions], marker='o', label="Stacked")
plt.title("Model Robustness Under Image Perturbations")
plt.ylabel("Accuracy"); plt.xlabel("Perturbation Type")
plt.legend(); plt.grid(True); plt.show()


# ─── Print all results ────────────────────────────────────────────────────────
print(f"\n===== Test Set Performance =====")
print(f"  SVM:            acc={svm_acc:.4f}  recall={svm_recall:.4f}")
print(f"  FNN:            acc={fnn_acc:.4f}  recall={fnn_recall:.4f}")
print(f"  RF-stacked:     acc={rf_acc:.4f}  recall={rf_recall:.4f}")
print(f"  LR-stacked:     acc={lr_acc:.4f}  recall={lr_recall:.4f}")
print(f"  RF-tuned:       acc={rf_acc_tuned:.4f}  recall={rf_recall_tuned:.4f}  [thresh={best_thresh:.2f}]")
print(f"  ROC-AUC (RF):   {roc_auc:.4f}")

print_metrics("SVM (DenseNet)",                  y_test_arr, svm_test_preds)
print_metrics("FNN (SIFT+GLCM)",                 y_test_arr, fnn_test_preds)
print_metrics("Stacked RF",                      y_test_arr, final_preds_rf)
print_metrics("Stacked LR",                      y_test_arr, final_preds_lr)
print_metrics("Stacked RF (threshold-tuned)",    y_test_arr, final_preds_rf_tuned)

print(f"\n===== {N_OUTER_FOLDS}-Fold Cross-Validation Results =====")
print(f"  CNN (DenseNet) : {cnn_mean:.4f}  ± {cnn_ci:.4f}")
print(f"  SIFT+GLCM      : {sift_mean:.4f}  ± {sift_ci:.4f}")
print(f"  Stacked        : {stack_mean:.4f}  ± {stack_ci:.4f}")

print(f"\n===== Statistical Tests =====")
print(f"  Paired t-test  CNN  vs Stacked : p = {t_cnn_vs_stack.pvalue:.4e}")
print(f"  Paired t-test  SIFT vs Stacked : p = {t_sift_vs_stack.pvalue:.4e}")
print(f"  Wilcoxon       CNN  vs Stacked : p = {w_cnn_vs_stack.pvalue:.4e}")
print(f"  Wilcoxon       SIFT vs Stacked : p = {w_sift_vs_stack.pvalue:.4e}")

print("\n===== Robustness Results =====")
print(f"  {'Condition':<14} {'CNN':>8} {'SIFT':>8} {'Stacked':>8}")
for k, v in robust_results.items():
    print(f"  {k:<14} {v[0]:>8.4f} {v[1]:>8.4f} {v[2]:>8.4f}")

print("\n===== Epoch Comparison =====")
for ep, res in results_epochs.items():
    print(f"  {ep} epochs — acc={res['acc']:.4f}  time={res['time']:.2f}s")


# ─── SHAP analysis — LinearExplainer on meta_lr ──────────────────────────────
# LinearExplainer is the correct explainer for Logistic Regression.
# It computes exact Shapley values using the model's coef_ directly — no
# approximation, no tree structure needed.
# stacked_train_oof is used as background data to compute the expected value E[f(x)].
import shap
_fig_counter = [0]

def savefig_and_show(stem, tight=True):
    _fig_counter[0] += 1
    fname = f"fig{_fig_counter[0]:02d}_{stem}"
    if tight:
        plt.tight_layout()
    plt.savefig(f"{fname}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fname}.pdf",           bbox_inches="tight")
    plt.show()
    plt.close()
feature_names = ["SVM_prob_fracture", "FNN_prob_fracture"]

explainer   = shap.LinearExplainer(meta_lr, stacked_train_oof)
sv          = explainer.shap_values(stacked_test)
# LinearExplainer returns a single 2D array (n_samples, n_features) for binary
# classification — no list or 3D unwrapping needed.

print("\nSHAP shape:", sv.shape, "  Input shape:", stacked_test.shape)

plt.figure()
shap.summary_plot(sv, stacked_test, feature_names=feature_names, show=False)
savefig_and_show("shap_beeswarm")

plt.figure()
shap.summary_plot(sv, stacked_test, feature_names=feature_names, plot_type="bar", show=False)
savefig_and_show("shap_bar")

print("\n===== SHAP Feature Importance Under Degradation =====")
shap_results = {
    "Original": (np.abs(sv[:, 0]).mean(), np.abs(sv[:, 1]).mean())
}
for name in perturbations:
    print(f"  Processing {name}...")
    X_dn_c, X_sg_c = corrupted_feats[name]            # reuse cached features
    stacked_c = meta_features(inner_main, X_dn_c, X_sg_c)
    sv_c = explainer.shap_values(stacked_c)
    shap_results[name] = (np.abs(sv_c[:, 0]).mean(), np.abs(sv_c[:, 1]).mean())

cond_s = list(shap_results.keys())
deep_v = [shap_results[c][0] for c in cond_s]
hc_v   = [shap_results[c][1] for c in cond_s]
x_s    = np.arange(len(cond_s)); w_s = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x_s - w_s/2, deep_v, w_s, label="DenseNet121 (Deep)",      color='steelblue', edgecolor='black')
ax.bar(x_s + w_s/2, hc_v,   w_s, label="SIFT+GLCM (Handcrafted)", color='coral',     edgecolor='black')
ax.set_xlabel("Condition"); ax.set_ylabel("Mean |SHAP Value|")
ax.set_title("Feature Group Contribution Under Image Degradation (Stacked LR)")
ax.set_xticks(x_s); ax.set_xticklabels(cond_s, rotation=15); ax.legend()
savefig_and_show("shap_degradation")

print(f"\n{'Condition':<15} {'Deep (SVM)':<18} {'Handcrafted (FNN)':<20}")
for c in cond_s:
    d, h = shap_results[c]
    print(f"{c:<15} {d:<18.4f} {h:<20.4f}")