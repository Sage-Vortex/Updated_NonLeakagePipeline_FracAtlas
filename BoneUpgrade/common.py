"""
common.py  (NEW FILE - put it next to main_pipeline.py)

Shared utilities for the revised, leakage-controlled HBFMID pipeline:
  * label derivation (binary Healthy vs Fracture) with a full audit trail
  * source-image / near-duplicate grouping (prevents augmented-copy leakage)
  * cached feature extraction incl. in-memory robustness perturbations
  * models: calibrated SVM, FNN (in-fold scaling, grouped early stopping),
    StackedHybrid (out-of-fold stacking, 2-D meta input)
  * metrics, Clopper-Pearson CIs, cluster bootstrap, corrected resampled t-test
"""
import os
import glob
import hashlib
import time
import warnings
import numpy as np
import cv2

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

warnings.filterwarnings("ignore", message=".*least populated class.*")
warnings.filterwarnings("ignore", message=".*Mean of empty slice.*")

# --------------------------------------------------------------------------- config
SEED = 42
BASE = os.environ.get(
    "HBFMID_BASE",
    os.path.join("Human Bone Fractures Multi-modal Image Dataset (HBFMID)", "Bone Fractures Detection"))
RESULTS_DIR = "results"
CACHE_DIR = "cache"

# From data.yaml: 0 Comminuted, 1 Greenstick, 2 Healthy, 3 Linear, 4 Oblique Displaced,
# 5 Oblique, 6 Segmental, 7 Spiral, 8 Transverse Displaced, 9 Transverse
CLASS_NAMES = {0: "Comminuted", 1: "Greenstick", 2: "Healthy", 3: "Linear", 4: "Oblique Displaced",
               5: "Oblique", 6: "Segmental", 7: "Spiral", 8: "Transverse Displaced", 9: "Transverse"}
HEALTHY_CLASSES = {2}
FRACTURE_CLASSES = {0, 1, 3, 4, 5, 6, 7, 8, 9}
# Decide this AFTER looking at the empty-label files listed in the log. If they are
# really healthy radiographs set True and say so in the paper.
EMPTY_LABEL_AS_HEALTHY = False

CONDITIONS = ["Original", "Noise", "Blur", "LowContrast", "LowResolution"]

DEFAULT_FNN_CFG = dict(batch_size=16, max_epochs=40, patience=5, fixed_epochs=None,
                       l2=1e-2, lr=1e-3, hidden=64)


# --------------------------------------------------------------------------- logging
def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg, flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "summary.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def log_section(title):
    log("\n" + "=" * 8 + f" {title} " + "=" * 8)


def save_fig(name, plt):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, name + ".png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(RESULTS_DIR, name + ".pdf"), bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------- labels
def _read_classes(label_file):
    cls = []
    with open(label_file) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            try:
                cls.append(int(float(parts[0])))
            except ValueError:
                continue
    return cls


def load_records(base=BASE, splits=("train", "valid")):
    """Binary label: 1 = fracture (any box of a fracture class), 0 = Healthy.
    Returns (records, report). Every dropped image is counted."""
    recs, report = [], {}
    for split in splits:
        img_dir = os.path.join(base, split, "images")
        lbl_dir = os.path.join(base, split, "labels")
        files = sorted(set(sum([glob.glob(os.path.join(img_dir, e))
                                for e in ("*.jpg", "*.jpeg", "*.png")], [])))
        c = dict(found=len(files), kept=0, missing_label=0, empty_label=0, mixed=0, unmapped=0)
        empties = []
        for p in files:
            lf = os.path.join(lbl_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
            if not os.path.exists(lf):
                c["missing_label"] += 1
                continue
            cls = _read_classes(lf)
            if not cls:
                c["empty_label"] += 1
                empties.append(p)
                if not EMPTY_LABEL_AS_HEALTHY:
                    continue
                label, cset = 0, set()
            else:
                cset = set(cls)
                has_f, has_h = bool(cset & FRACTURE_CLASSES), bool(cset & HEALTHY_CLASSES)
                if has_f and has_h:
                    c["mixed"] += 1
                if has_f:
                    label = 1
                elif has_h:
                    label = 0
                else:
                    c["unmapped"] += 1
                    continue
            recs.append(dict(path=p, split=split, label=label, classes=tuple(sorted(cset)), label_path=lf))
            c["kept"] += 1
        c["empty_files"] = empties
        report[split] = c
    return recs, report


def unpack(recs):
    paths = [r["path"] for r in recs]
    y = np.array([r["label"] for r in recs], dtype=int)
    split = np.array([r["split"] for r in recs])
    raw = [set(r["classes"]) for r in recs]
    return paths, y, split, raw


# --------------------------------------------------------------------------- groups
def source_id(path):
    """Roboflow names augmented copies <name>_jpg.rf.<hash>.jpg -> same <name>_jpg."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.split(".rf.")[0]


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _phash_variants(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(f"Could not read {path}")
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = []
    for v in (g, g[:, ::-1], g[::-1, :], g[::-1, ::-1]):          # original + flips
        d = cv2.dct(np.ascontiguousarray(v))
        blk = d[:8, :8].flatten()
        out.append(np.packbits((blk > np.median(blk[1:])).astype(np.uint8)))
    return np.stack(out)                                             # (4, 8)


def phash_matrix(paths_a, paths_b=None):
    """Min Hamming distance (over flips) between perceptual hashes. (na, nb) int matrix."""
    Ha = np.stack([_phash_variants(p) for p in paths_a])
    Hb = Ha if paths_b is None else np.stack([_phash_variants(p) for p in paths_b])
    best = np.full((len(Ha), len(Hb)), 255, dtype=np.int32)
    for v in range(4):
        x = Ha[:, 0, None, :] ^ Hb[None, :, v, :]
        best = np.minimum(best, _POP[x].sum(-1).astype(np.int32))
    return best


def build_groups(paths, y=None, use_phash=True, thr=3):
    """Group = connected component of (same Roboflow source name) U (near-duplicate pHash).
    Returns (group_ids, info)."""
    y_arr = None if y is None else np.asarray(y)
    n_stems_only = len(set(source_id(p) for p in paths))
    # File stems restart in every class folder (e.g. '114_jpg' exists in several folders), so the
    # stem alone merges unrelated radiographs. Stem + binary label keeps real copies together
    # (augmentation never changes Healthy vs fracture) without merging Healthy with fracture.
    src = [source_id(p) + (f"|{int(y_arr[i])}" if y_arr is not None else "") for i, p in enumerate(paths)]
    uniq = {s: i for i, s in enumerate(dict.fromkeys(src))}
    parent = list(range(len(uniq)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    n_links = 0
    if use_phash:
        D = phash_matrix(paths)
        iu = np.triu_indices(len(paths), 1)
        mask = D[iu] <= thr
        for i, j in zip(iu[0][mask], iu[1][mask]):
            a, b = find(uniq[src[i]]), find(uniq[src[j]])
            if a != b:
                parent[a] = b
                n_links += 1
    roots = [find(uniq[s]) for s in src]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    groups = np.array([remap[r] for r in roots], dtype=int)
    sizes = np.bincount(groups)
    info = dict(n_images=len(paths), n_stems_ignoring_label=n_stems_only, n_filename_sources=len(uniq),
                n_groups=len(sizes),
                phash_merges=n_links, max_group_size=int(sizes.max()),
                mean_group_size=float(sizes.mean()), mixed_class_groups=None)
    if y_arr is not None:
        info["mixed_class_groups"] = int(sum(len(set(y_arr[groups == g])) > 1 for g in range(len(sizes))))
        info["groups_class0"] = int(len(set(groups[y_arr == 0])))
        info["groups_class1"] = int(len(set(groups[y_arr == 1])))
        info["images_per_group_class0"] = float((y_arr == 0).sum() / max(info["groups_class0"], 1))
    return groups, info


def smoke_subset(y, groups, n_h=40, n_f=110):
    """Whole groups only; used when SMOKE=1 to test everything quickly on real data."""
    chosen, ch, cf = [], 0, 0
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        lab = y[idx[0]]
        if lab == 0 and ch + len(idx) <= n_h:
            chosen += list(idx); ch += len(idx)
        elif lab == 1 and cf + len(idx) <= n_f:
            chosen += list(idx); cf += len(idx)
    return np.array(sorted(chosen))


# --------------------------------------------------------------------------- perturbations
def apply_condition(img, cond, rng):
    if cond == "Original":
        return img
    if cond == "Noise":
        return np.clip(img.astype(np.float32) + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
    if cond == "Blur":
        return cv2.GaussianBlur(img, (5, 5), 0)
    if cond == "LowContrast":
        return cv2.convertScaleAbs(img, alpha=0.6, beta=0)
    if cond == "LowResolution":
        h, w = img.shape[:2]
        return cv2.resize(cv2.resize(img, (int(w * 0.5), int(h * 0.5))), (w, h))
    raise ValueError(cond)


def _iter_gray_chunks(paths, cond, chunk=64):
    for s in range(0, len(paths), chunk):
        imgs = []
        for i in range(s, min(s + chunk, len(paths))):
            g = cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise ValueError(f"Could not read {paths[i]}")
            rng = np.random.default_rng(SEED * 1000 + i)     # same noise for both branches
            imgs.append(apply_condition(g, cond, rng))
        yield imgs


def _hash_paths(paths):
    return hashlib.md5("|".join(paths).encode("utf-8")).hexdigest()[:10]


def get_features(paths, cond="Original", kind="dn", blur=True):
    """kind='dn' -> DenseNet121 (1024-d); kind='sg' -> SIFT+GLCM (134-d). Cached on disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = f"{kind}_{cond}" + ("" if kind == "dn" else ("_blur" if blur else "_noblur"))
    fn = os.path.join(CACHE_DIR, f"{tag}_{_hash_paths(paths)}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    log(f"  extracting {tag} for {len(paths)} images (cached afterwards) ...")
    out = []
    if kind == "dn":
        from densenet_extractor import extract_densenet_from_arrays
        for imgs in _iter_gray_chunks(paths, cond):
            out.append(extract_densenet_from_arrays(imgs))
    else:
        from sift_glcm_extractor import extract_sift_glcm_from_arrays
        for imgs in _iter_gray_chunks(paths, cond):
            out.append(extract_sift_glcm_from_arrays(imgs, blur=blur))
    X = np.concatenate(out).astype(np.float32)
    np.save(fn, X)
    return X


# --------------------------------------------------------------------------- models
class SVMModel:
    """In-fold StandardScaler + RBF-SVM + Platt (sigmoid) calibration fitted with
    group-aware inner splits. predict_proba returns P(fracture)."""

    def __init__(self, seed=SEED, C=1.0, n_cal=5):
        self.seed, self.C, self.n_cal = seed, C, n_cal

    def fit(self, X, y, groups=None):
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        if groups is not None:
            cv = list(StratifiedGroupKFold(self.n_cal, shuffle=True, random_state=self.seed).split(Xs, y, groups))
        else:
            cv = list(StratifiedKFold(self.n_cal, shuffle=True, random_state=self.seed).split(Xs, y))
        base = SVC(kernel="rbf", C=self.C, gamma="scale", class_weight="balanced", random_state=self.seed)
        self.clf = CalibratedClassifierCV(base, method="sigmoid", cv=cv).fit(Xs, y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


class FNNModel:
    """Dense(64,ReLU,L2) -> Dense(2,softmax). In-fold StandardScaler (scale=True).
    Epochs by early stopping on a GROUPED 20% inner validation split (class-weighted
    val loss) unless cfg['fixed_epochs'] is set (e.g. 5 to mimic the original paper)."""

    def __init__(self, seed=SEED, cfg=None, scale=True):
        self.seed, self.scale = seed, scale
        self.cfg = dict(DEFAULT_FNN_CFG)
        if cfg:
            self.cfg.update(cfg)
        self.best_epoch = None

    def _tx(self, X):
        return self.sc.transform(X) if self.sc is not None else X

    def fit(self, X, y, groups=None):
        import tensorflow as tf
        from tensorflow.keras import layers, models, regularizers, initializers, callbacks, optimizers
        cfg = self.cfg
        tf.keras.utils.set_random_seed(self.seed)
        self.sc = StandardScaler().fit(X) if self.scale else None
        Xs = self._tx(X).astype(np.float32)
        Y = np.eye(2, dtype=np.float32)[y]
        n = len(y)
        n0, n1 = max(int((y == 0).sum()), 1), max(int((y == 1).sum()), 1)
        sw = np.where(y == 0, n / (2 * n0), n / (2 * n1)).astype(np.float32)   # 'balanced'
        self.model = models.Sequential([
            layers.Input(shape=(Xs.shape[1],)),
            layers.Dense(cfg["hidden"], activation="relu",
                         kernel_regularizer=regularizers.l2(cfg["l2"]),
                         kernel_initializer=initializers.GlorotUniform(seed=self.seed)),
            layers.Dense(2, activation="softmax",
                         kernel_initializer=initializers.GlorotUniform(seed=self.seed + 1)),
        ])
        self.model.compile(optimizer=optimizers.Adam(cfg["lr"]), loss="categorical_crossentropy")

        use_es = cfg["fixed_epochs"] is None
        if use_es:
            if groups is not None:
                sp = StratifiedGroupKFold(5, shuffle=True, random_state=self.seed).split(Xs, y, groups)
            else:
                sp = StratifiedKFold(5, shuffle=True, random_state=self.seed).split(Xs, y)
            tr_i, va_i = next(iter(sp))
            if len(np.unique(y[va_i])) < 2 or len(np.unique(y[tr_i])) < 2:
                use_es = False
        if use_es:
            hist = self.model.fit(
                Xs[tr_i], Y[tr_i], sample_weight=sw[tr_i],
                validation_data=(Xs[va_i], Y[va_i], sw[va_i]),
                epochs=cfg["max_epochs"], batch_size=cfg["batch_size"], verbose=0,
                callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"],
                                                   restore_best_weights=True)])
            self.best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
        else:
            ep = cfg["fixed_epochs"] or 10
            self.model.fit(Xs, Y, sample_weight=sw, epochs=ep, batch_size=cfg["batch_size"], verbose=0)
            self.best_epoch = ep
        return self

    def predict_proba(self, X):
        Xs = self._tx(X).astype(np.float32)
        return self.model(Xs, training=False).numpy()[:, 1]

    def n_params(self):
        return int(self.model.count_params())


class StackedHybrid:
    """DenseNet->SVM  +  SIFT/GLCM->FNN, stacked by LR (primary) and RF (secondary).
    * meta-features = out-of-fold P(fracture) of each branch (2-D, not the redundant 4-D)
    * inner folds are grouped by source image
    * at inference the meta-input is the mean of the K inner-fold base models
      (matches the distribution the meta-classifier was trained on)
    * also fits full-data standalone SVM / FNN baselines
    * Youden threshold is chosen on out-of-fold META predictions of the training data only."""

    def __init__(self, seed=SEED, n_inner=5, fnn_cfg=None):
        self.seed, self.n_inner, self.fnn_cfg = seed, n_inner, fnn_cfg

    def fit(self, Xdn, Xsg, y, groups):
        splits = list(StratifiedGroupKFold(self.n_inner, shuffle=True, random_state=self.seed).split(Xdn, y, groups))
        self.inner_svm, self.inner_fnn = [], []
        oof = np.zeros((len(y), 2))
        for k, (tr, va) in enumerate(splits):
            svm = SVMModel(self.seed + k).fit(Xdn[tr], y[tr], groups[tr])
            fnn = FNNModel(self.seed + k, self.fnn_cfg).fit(Xsg[tr], y[tr], groups[tr])
            oof[va, 0] = svm.predict_proba(Xdn[va])
            oof[va, 1] = fnn.predict_proba(Xsg[va])
            self.inner_svm.append(svm)
            self.inner_fnn.append(fnn)
        self.oof = oof
        self.meta_lr = LogisticRegression(max_iter=500, random_state=self.seed).fit(oof, y)
        self.meta_rf = RandomForestClassifier(n_estimators=50, random_state=self.seed).fit(oof, y)
        cvs = list(StratifiedGroupKFold(self.n_inner, shuffle=True, random_state=self.seed + 7).split(oof, y, groups))
        oof_meta = cross_val_predict(LogisticRegression(max_iter=500, random_state=self.seed),
                                     oof, y, cv=cvs, method="predict_proba")[:, 1]
        fpr, tpr, th = roc_curve(y, oof_meta)
        self.thr_lr = float(np.clip(th[np.argmax(tpr - fpr)], 0.0, 1.0))

        def _youden(score):
            f, t, h = roc_curve(y, score)
            return float(np.clip(h[np.argmax(t - f)], 0.0, 1.0))
        self.thr_svm = _youden(oof[:, 0])      # threshold from out-of-fold training predictions only
        self.thr_fnn = _youden(oof[:, 1])
        self.svm_full = SVMModel(self.seed + 100).fit(Xdn, y, groups)
        self.fnn_full = FNNModel(self.seed + 100, self.fnn_cfg).fit(Xsg, y, groups)
        self.epochs_chosen = [m.best_epoch for m in self.inner_fnn] + [self.fnn_full.best_epoch]
        return self

    def predict(self, Xdn, Xsg):
        p_svm = np.mean([m.predict_proba(Xdn) for m in self.inner_svm], axis=0)
        p_fnn = np.mean([m.predict_proba(Xsg) for m in self.inner_fnn], axis=0)
        mi = np.column_stack([p_svm, p_fnn])
        return dict(svm=self.svm_full.predict_proba(Xdn), fnn=self.fnn_full.predict_proba(Xsg),
                    svm_ens=p_svm, fnn_ens=p_fnn, meta_in=mi,
                    stack_lr=self.meta_lr.predict_proba(mi)[:, 1],
                    stack_rf=self.meta_rf.predict_proba(mi)[:, 1])


# --------------------------------------------------------------------------- metrics
def cp_ci(k, n, alpha=0.05):
    """Clopper-Pearson exact interval."""
    from scipy.stats import beta
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def metrics_from(y, pred, score=None, light=False):
    y = np.asarray(y); pred = np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    m = dict(acc=(tp + tn) / len(y), sens=sens, spec=spec,
             ppv=tp / (tp + fp) if tp + fp else np.nan, npv=tn / (tn + fn) if tn + fn else np.nan,
             f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
             bal_acc=np.nanmean([sens, spec]), mcc=(tp * tn - fp * fn) / den if den else 0.0,
             pred_frac_rate=float(pred.mean()), tp=tp, fn=fn, fp=fp, tn=tn)
    if not light and score is not None and len(np.unique(y)) == 2:
        m["auc"] = roc_auc_score(y, score)
        m["pr_auc_healthy"] = average_precision_score(1 - y, -np.asarray(score))
        m["pr_auc_fracture"] = average_precision_score(y, score)
    elif not light:
        m["auc"] = m["pr_auc_healthy"] = m["pr_auc_fracture"] = np.nan
    return m


def metrics_dict(y, p, thr=0.5, light=False):
    p = np.asarray(p)
    m = metrics_from(y, p >= thr, p, light)
    if not light:
        m["brier"] = float(np.mean((p - np.asarray(y)) ** 2))
    return m


def make_boot_indices(groups, n_boot, seed=SEED):
    """Cluster bootstrap: resample whole source groups with replacement."""
    ug = np.unique(groups)
    members = [np.where(groups == g)[0] for g in ug]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[s] for s in rng.integers(0, len(ug), len(ug))]) for _ in range(n_boot)]


def eval_model(y, P, thr, boot_idx, light=False):
    """P: (R, N) probabilities from R repeats. Metric = mean over repeats.
    Returns (point_estimates, list_of_bootstrap_dicts)."""
    R = P.shape[0]

    def stat(idx):
        ms = []
        for r in range(R):
            t = thr if np.isscalar(thr) else thr[r, idx]
            ms.append(metrics_dict(y[idx], P[r, idx], t, light))
        return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}

    point = stat(np.arange(len(y)))
    boots = [stat(i) for i in boot_idx]
    return point, boots


def ci_of(boots, key):
    v = np.array([b[key] for b in boots], dtype=float)
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def fmt(point, boots, key, pct=True):
    v, (lo, hi) = point[key], ci_of(boots, key)
    return f"{v*100:.2f} [{lo*100:.2f}, {hi*100:.2f}]" if pct else f"{v:.4f} [{lo:.4f}, {hi:.4f}]"


def diff_ci(boots_a, boots_b, pa, pb, key):
    d = np.array([a[key] - b[key] for a, b in zip(boots_a, boots_b)], dtype=float)
    return pa[key] - pb[key], tuple(np.nanpercentile(d, [2.5, 97.5]))


# --------------------------------------------------------------------------- statistics
def corrected_resampled_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected paired t-test for resampled/CV scores."""
    from scipy.stats import t as tdist
    d = np.asarray(a, float) - np.asarray(b, float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt(var * (1.0 / k + n_test / n_train))
    return float(t), float(2 * (1 - tdist.cdf(abs(t), k - 1)))


def wilcoxon_report(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    n_zero = int((d == 0).sum())
    try:
        r = wilcoxon(a, b, zero_method="wilcox")
        return float(r.statistic), float(r.pvalue), n_zero
    except ValueError:
        return float("nan"), 1.0, n_zero


def cohens_dz(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    s = d.std(ddof=1)
    return float(d.mean() / s) if s > 0 else 0.0


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def calibration_slope_intercept(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])