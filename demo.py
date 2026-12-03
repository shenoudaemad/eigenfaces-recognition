"""Eigenfaces: PCA face space from scratch on LFW, NN classification, reconstruction."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

from src.pca import PCA

os.makedirs("results", exist_ok=True)
lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.5, color=False)
X, y, names = lfw.data, lfw.target, lfw.target_names
h, w = lfw.images.shape[1:]
print(f"dataset: {X.shape[0]} faces, {len(names)} people, {h}x{w}px")

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
NC = 100
pca = PCA(NC).fit(Xtr)
Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)

# 1-NN in whitened face space (Mahalanobis-like scaling, then unit norm)
def whiten(Z, evr):
    W = Z / np.sqrt(np.maximum(evr, 1e-10))
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)

Wtr = whiten(Ztr, pca.explained_variance_ratio_)
Wte = whiten(Zte, pca.explained_variance_ratio_)
d = ((Wte[:, None, :] - Wtr[None, :, :]) ** 2).sum(axis=2)
yp = ytr[d.argmin(axis=1)]
acc = float((yp == yte).mean())
per_person = {names[t]: [int((yp[yte == t] == t).sum()), int((yte == t).sum())] for t in np.unique(yte)}
report = {"n_faces": int(X.shape[0]), "n_people": int(len(names)), "image": [int(h), int(w)],
          "n_components": NC, "classifier": "1-NN in whitened PCA space", "test_accuracy": round(acc, 4),
          "explained_variance_150": round(float(pca.explained_variance_ratio_.sum()), 4),
          "per_person_correct": per_person}
print(f"test accuracy: {acc:.4f}; variance kept by 150 comps: {report['explained_variance_150']}")

# eigenfaces gallery
fig, axes = plt.subplots(3, 5, figsize=(10, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(pca.components_[i].reshape(h, w), cmap="gray")
    ax.set_title(f"PC{i+1} {pca.explained_variance_ratio_[i]:.1%}", fontsize=8)
    ax.axis("off")
fig.suptitle("Top 15 eigenfaces")
fig.tight_layout(); fig.savefig("results/eigenfaces.png", dpi=110)

# reconstruction with growing number of components
rng = np.random.default_rng(0)
pick = rng.choice(len(Xte), 5, replace=False)
fig, axes = plt.subplots(len(pick), 5, figsize=(10, 2 * len(pick)))
for row, idx in enumerate(pick):
    axes[row, 0].imshow(Xte[idx].reshape(h, w), cmap="gray")
    axes[row, 0].set_ylabel(names[yte[idx]], fontsize=8)
    for col, nc in enumerate([10, 30, 60, 150]):
        p = PCA(nc).fit(Xtr)
        rec = p.inverse_transform(p.transform(Xte[idx:idx + 1]))[0]
        axes[row, col + 1].imshow(rec.reshape(h, w), cmap="gray")
        if row == 0:
            axes[row, col + 1].set_title(f"{nc} PCs", fontsize=8)
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].set_title("original", fontsize=8)
fig.suptitle("Reconstruction vs number of eigenfaces")
fig.tight_layout(); fig.savefig("results/reconstruction.png", dpi=110)

# explained variance curve
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(np.cumsum(pca.explained_variance_ratio_) * 100)
ax.set_xlabel("components"); ax.set_ylabel("cumulative variance %"); ax.grid(True)
ax.set_title("Explained variance")
fig.tight_layout(); fig.savefig("results/explained_variance.png", dpi=110)

with open("results/metrics.json", "w") as f:
    json.dump(report, f, indent=2)
print("done")
