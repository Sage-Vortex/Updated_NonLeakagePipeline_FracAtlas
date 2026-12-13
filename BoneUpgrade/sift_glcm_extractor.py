"""
sift_glcm_extractor.py  (REPLACES your current file)

Handcrafted branch, defined EXACTLY as in the paper:
  * optional 5x5 Gaussian blur (sigma derived from kernel size), then resize 224x224
  * SIFT: mean of all 128-d descriptors (zeros if no keypoints)      -> 128 values
  * GLCM: distance 1, angle 0 deg, 256 levels, symmetric, normalised -> 6 values
          (contrast, dissimilarity, homogeneity, energy, correlation, ASM)
          NOTE: energy = sqrt(ASM), so these two are mathematically redundant.

New: `blur` and `parts` switches (for the ablation study) and keypoint statistics
(for reporting how many images had no SIFT keypoints).
Works on file paths OR in-memory grayscale arrays.
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
_sift = cv2.SIFT_create()


def preprocess_gray(img, blur=True):
    if blur:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.resize(img, (224, 224))


def sift_vector(img):
    _, des = _sift.detectAndCompute(img, None)
    if des is None or len(des) == 0:
        return np.zeros(128, np.float32), 0
    return des.mean(axis=0).astype(np.float32), int(len(des))


def glcm_vector(img):
    glcm = graycomatrix(img, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    return np.array([graycoprops(glcm, p)[0, 0] for p in GLCM_PROPS], dtype=np.float32)


def extract_sift_glcm_from_arrays(gray_images, blur=True, parts="both", return_stats=False):
    feats, n_kp = [], []
    for g in gray_images:
        img = preprocess_gray(g, blur=blur)
        s, k = sift_vector(img)
        n_kp.append(k)
        gl = glcm_vector(img)
        if parts == "sift":
            feats.append(s)
        elif parts == "glcm":
            feats.append(gl)
        else:
            feats.append(np.hstack([s, gl]))
    X = np.array(feats, dtype=np.float32)
    if return_stats:
        n_kp = np.array(n_kp)
        return X, {"images": len(n_kp), "no_keypoints": int((n_kp == 0).sum()),
                   "kp_median": float(np.median(n_kp)), "kp_min": int(n_kp.min()),
                   "kp_max": int(n_kp.max())}
    return X


def extract_sift_glcm_features(image_paths, blur=True, parts="both"):
    imgs = []
    for p in image_paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"Could not read image at {p}")
        imgs.append(g)
    return extract_sift_glcm_from_arrays(imgs, blur=blur, parts=parts)


if __name__ == "__main__":
    import sys
    f = extract_sift_glcm_features(sys.argv[1:2])
    print("feature vector shape:", f.shape)
