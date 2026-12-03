"""Gradio app: eigenfaces (PCA from scratch) face recognition on LFW."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import gradio as gr
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

from src.pca import PCA

print("Loading LFW (downloaded once, then cached) ...")
lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.5, color=False)
X, y, names = lfw.data, lfw.target, lfw.target_names
h, w = lfw.images.shape[1:]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
NC = 100
pca = PCA(NC).fit(Xtr)
evr = pca.explained_variance_ratio_


def whiten(Z):
    W = Z / np.sqrt(np.maximum(evr, 1e-10))
    return W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)


Wtr = whiten(pca.transform(Xtr))
acc = float((ytr[((whiten(pca.transform(Xte))[:, None] - Wtr[None]) ** 2).sum(2).argmin(1)] == yte).mean())


def identify(face_vec):
    d = ((whiten(pca.transform(face_vec[None])) - Wtr) ** 2).sum(1)
    order = np.argsort(d)
    scores = {}
    for j in order[:15]:  # soft vote over the 15 nearest faces
        scores[names[ytr[j]]] = scores.get(names[ytr[j]], 0) + 1 / (1e-6 + d[j])
    tot = sum(scores.values())
    return {str(k): float(v / tot) for k, v in scores.items()}, str(names[ytr[order[0]]])


def recon_fig(vec):
    fig, axes = plt.subplots(1, 5, figsize=(9, 2.2))
    axes[0].imshow(vec.reshape(h, w), cmap="gray"); axes[0].set_title("input", fontsize=8)
    for ax, nc in zip(axes[1:], (10, 30, 60, 100)):
        z = pca.transform(vec[None]); z[:, nc:] = 0
        ax.imshow(pca.inverse_transform(z)[0].reshape(h, w), cmap="gray"); ax.set_title(f"{nc} eigenfaces", fontsize=8)
    for ax in axes: ax.axis("off")
    fig.tight_layout(); return fig


def test_face(i):
    i = int(i) % len(Xte)
    probs, top = identify(Xte[i])
    verdict = f"Predicted **{top}**, true identity **{names[yte[i]]}** ({'correct' if top == names[yte[i]] else 'wrong'})"
    return (Xte[i].reshape(h, w) - Xte[i].min()) / (np.ptp(Xte[i]) + 1e-9), probs, verdict, recon_fig(Xte[i])


def upload_face(img):
    if img is None:
        raise gr.Error("Upload a face photo.")
    g = Image.fromarray(img).convert("L").resize((w, h))
    v = np.asarray(g, dtype=np.float64).ravel()
    v = (v - v.mean()) / (v.std() + 1e-9) * X.std() + X.mean()
    probs, top = identify(v)
    return probs, f"Closest match among the {len(names)} known people: **{top}**", recon_fig(v)


def eigenfaces_fig():
    fig, axes = plt.subplots(3, 5, figsize=(9, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(pca.components_[i].reshape(h, w), cmap="gray"); ax.set_title(f"PC{i+1} {evr[i]:.1%}", fontsize=8); ax.axis("off")
    fig.tight_layout(); return fig


with gr.Blocks(title="Eigenfaces recognition") as demo:
    gr.Markdown(f"# Eigenfaces face recognition (PCA from scratch)\nTrained on LFW ({len(names)} people: {', '.join(names)}). "
                f"Whitened 1-NN test accuracy **{acc:.1%}**.")
    with gr.Tab("Test-set faces"):
        idx = gr.Slider(0, len(Xte) - 1, value=0, step=1, label="Test face number")
        btn = gr.Button("Recognize", variant="primary")
        with gr.Row():
            face = gr.Image(label="Face", height=200, image_mode="L")
            lab = gr.Label(label="Match scores", num_top_classes=5)
        verdict = gr.Markdown(); rec = gr.Plot(label="Reconstruction")
        btn.click(test_face, idx, [face, lab, verdict, rec])
        idx.release(test_face, idx, [face, lab, verdict, rec])
    with gr.Tab("Your own photo"):
        gr.Markdown("Upload a cropped front-facing face. It is matched against the people the model knows.")
        up = gr.Image(type="numpy", label="Face photo"); b2 = gr.Button("Recognize", variant="primary")
        l2 = gr.Label(num_top_classes=5); v2 = gr.Markdown(); r2 = gr.Plot()
        b2.click(upload_face, up, [l2, v2, r2])
    with gr.Tab("Eigenfaces"):
        gr.Plot(eigenfaces_fig())

if __name__ == "__main__":
    demo.launch()
