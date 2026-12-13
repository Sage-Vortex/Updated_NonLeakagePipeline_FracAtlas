"""
densenet_extractor.py  (REPLACES your current file)

Frozen ImageNet DenseNet121 used purely as a feature extractor.
  * all layers frozen, inference only, no fine-tuning
  * include_top=False, global-average pooling -> 1024-d vector
  * batched (much faster than one image at a time)
  * works on file paths OR on in-memory grayscale arrays (needed for the
    in-memory robustness perturbations, which avoids JPEG re-compression)

Smoke-testing offline: set environment variable HBFMID_DENSENET_WEIGHTS=none
(random weights, features are meaningless - only for checking the code runs).
"""
import os
import numpy as np
import cv2
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input

_W = os.environ.get("HBFMID_DENSENET_WEIGHTS", "imagenet")
_W = None if _W.lower() == "none" else _W

base_model = DenseNet121(weights=_W, include_top=False, pooling="avg")
base_model.trainable = False          # frozen: never fine-tuned

# Lower this (e.g. set HBFMID_BATCH=4) if you run out of RAM.
DEFAULT_BATCH = int(os.environ.get("HBFMID_BATCH", "16"))


def prep_gray_for_densenet(gray):
    """uint8 grayscale -> 224x224x3 float32 (0-255), before preprocess_input."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    rgb = cv2.resize(rgb, (224, 224))
    return rgb.astype(np.float32)


def extract_densenet_from_arrays(gray_images, batch_size=None):
    batch_size = batch_size or DEFAULT_BATCH
    feats = []
    for i in range(0, len(gray_images), batch_size):
        batch = np.stack([prep_gray_for_densenet(g) for g in gray_images[i:i + batch_size]])
        batch = preprocess_input(batch)
        feats.append(base_model(batch, training=False).numpy())
    return np.concatenate(feats).astype(np.float32)


def extract_densenet_features(image_paths, batch_size=None):
    imgs = []
    for p in image_paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"Could not read image: {p}")
        imgs.append(g)
    return extract_densenet_from_arrays(imgs, batch_size=batch_size)
