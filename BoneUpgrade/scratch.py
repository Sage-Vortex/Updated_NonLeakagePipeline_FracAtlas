import cv2, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import load_records, unpack, build_groups
recs, _ = load_records(); paths, y, split, raw = unpack(recs); groups, _ = build_groups(paths, y)
fig, ax = plt.subplots(2, 5, figsize=(15, 6))
for a, g in zip(ax.ravel(), sorted(set(groups[y == 0]))):
    i = np.where(groups == g)[0][0]
    a.imshow(cv2.imread(paths[i], 0), cmap="gray"); a.set_title(f"group {g}: {(groups == g).sum()} imgs"); a.axis("off")
plt.savefig("results/healthy_groups.png", dpi=150)