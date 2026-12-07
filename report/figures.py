"""
Figures of the report (report/fig/*.png). Run with a Python that has matplotlib:
    python report/figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch   # noqa: E402
from PIL import Image                                 # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "fig"
FIG.mkdir(parents=True, exist_ok=True)
EXP = ROOT / "docs" / "experiments"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, GREY, RED = "#2f6db3", "#e08a2c", "#3a9a5b", "#8a8a8a", "#c0392b"
TRAIN = ["roboracingleague_1", "circuit_launch", "generated_track", "warehouse", "warren",
         "waveshare", "sparkfun_avc", "generated_road"]


def box(ax, x, y, w, h, text, color, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                fc=color, ec="none", alpha=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="white", wrap=True)


def arrow(ax, a, b, text=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1.2, color="#444"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.06, text, ha="center", fontsize=7, color="#444")


def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 10), ax.set_ylim(-0.75, 3.2), ax.axis("off")
    ax.text(2.4, 3.05, "PC (CPU i5, 8 Go) : simulation en temps réel", ha="center", fontsize=7.5, weight="bold", color="#333")
    ax.text(7.6, 3.05, "Kaggle : entraînement", ha="center", fontsize=7.5, weight="bold", color="#333")
    ax.plot([5.0, 5.0], [0.1, 3.0], ls="--", color="#bbb", lw=1)
    box(ax, 0.1, 1.9, 2.1, 0.8, "Simulateur\nDonkeyCar", GREY, 7)
    box(ax, 2.7, 1.9, 2.1, 0.8, "Enseignant\n(autopilote,\nposition exacte)", ORANGE, 7)
    box(ax, 0.1, 0.4, 2.1, 0.8, "Enregistrement\nimage + commandes", BLUE, 7)
    box(ax, 2.7, 0.4, 2.1, 0.8, "Prétraitement\n64x160 (.npz)", BLUE, 7)
    box(ax, 5.3, 0.4, 2.1, 0.8, "Dataset Kaggle\n(132 000 images)", BLUE, 7)
    box(ax, 5.3, 1.9, 2.1, 0.8, "Entraînement CNN\n(CPU/GPU Kaggle)", GREEN, 7)
    box(ax, 7.8, 1.9, 2.1, 0.8, "Sélection\n+ fusion", GREEN, 7)
    box(ax, 7.8, 0.4, 2.1, 0.8, "Évaluation\nen conduite", RED, 7)
    arrow(ax, (2.7, 2.3), (2.2, 2.3))
    arrow(ax, (1.15, 1.9), (1.15, 1.2))
    arrow(ax, (2.2, 0.8), (2.7, 0.8))
    arrow(ax, (4.8, 0.8), (5.3, 0.8))
    arrow(ax, (6.35, 1.2), (6.35, 1.9))
    arrow(ax, (7.4, 2.3), (7.8, 2.3))
    arrow(ax, (8.85, 1.9), (8.85, 1.2))
    ax.add_patch(FancyArrowPatch((8.85, 0.4), (1.15, 0.4), connectionstyle="arc3,rad=-0.12",
                                 arrowstyle="-|>", mutation_scale=10, lw=1, ls="--", color=RED))
    ax.text(5.0, -0.62, "DAgger : le CNN conduit, l'enseignant donne la bonne commande pour chaque image",
            fontsize=7, color=RED, ha="center")
    fig.savefig(FIG / "pipeline.png")


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    ax.set_xlim(0, 10.4), ax.set_ylim(0, 2), ax.axis("off")
    items = [("Image\n3x64x160", GREY, 0.95), ("Conv 5x5\n/2, 24", BLUE, 0.82), ("Conv 5x5\n/2, 32", BLUE, 0.82),
             ("Conv 3x3\n/2, 48", BLUE, 0.82), ("Conv 3x3\n64", BLUE, 0.82), ("Conv 3x3\n64", BLUE, 0.82),
             ("Aplatir\n+ vitesse", GREY, 0.9), ("FC 100\nDropout", GREEN, 0.82), ("FC 50", GREEN, 0.7),
             ("direction\naccél.\nfrein", ORANGE, 0.9)]
    x = 0.05
    for i, (t, c, w) in enumerate(items):
        box(ax, x, 0.55, w, 0.9, t, c, fs=6.5)
        if i:
            arrow(ax, (x - 0.2, 1.0), (x, 1.0))
        x += w + 0.2
    ax.text(5.2, 0.15, "Chaque convolution : BatchNorm + ReLU.  ~1 M paramètres, 8 ms par image sur le CPU du PC.",
            ha="center", fontsize=7, color="#444")
    fig.savefig(FIG / "architecture.png")


def tracks(snap_dir: Path):
    """One camera image per track (data/raw sessions, plus snapshots for the test track)."""
    raw = ROOT / "data" / "raw"
    names = TRAIN + ["mountain_track", "mini_monaco"]
    imgs = {}
    for sc in names:
        sess = sorted(p for p in raw.glob(f"*_{sc}_*") if (p / "images").is_dir())
        if sess:
            files = sorted((sess[0] / "images").glob("*.png"))
            imgs[sc] = Image.open(files[min(len(files) - 1, 400)])
        elif (snap_dir / f"{sc}.png").is_file():
            imgs[sc] = Image.open(snap_dir / f"{sc}.png")
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 2.5))
    for ax, sc in zip(axes.flat, names):
        ax.axis("off")
        if sc in imgs:
            ax.imshow(imgs[sc])
            ax.axhline(80, color="yellow", lw=0.6, ls="--")
            ax.axhline(215, color="yellow", lw=0.6, ls="--")
        role = "test" if sc == "mini_monaco" else "validation" if sc == "mountain_track" else "entraînement"
        col = RED if role == "test" else ORANGE if role == "validation" else "#222"
        ax.set_title(f"{sc}\n({role})", fontsize=6.5, color=col)
    fig.savefig(FIG / "tracks.png")


def curves(runs: dict):
    """Training curves: steering RMSE on training-track validation vs unseen track, per epoch."""
    fig, axes = plt.subplots(1, len(runs), figsize=(7.2, 2.3), sharey=True)
    for ax, (title, path) in zip(np.atleast_1d(axes), runs.items()):
        h = json.loads(Path(path).read_text())["history"]
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["seen_steer_rmse"] for r in h], "-o", ms=3, color=BLUE, label="pistes d'entraînement (val.)")
        ax.plot(ep, [r["unseen_steer_rmse"] for r in h], "-o", ms=3, color=RED, label="mountain_track (jamais vue)")
        best = int(np.argmin([r["unseen_steer_rmse"] for r in h]))
        ax.axvline(ep[best], color=RED, ls=":", lw=1)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("époque")
    np.atleast_1d(axes)[0].set_ylabel("RMSE direction")
    np.atleast_1d(axes)[0].legend(fontsize=6.5, frameon=False)
    fig.savefig(FIG / "curves.png")


def results(models: dict, tracks: list):
    """Heatmap of closed-loop results: clean laps (number) and colour = departures per simulated minute."""
    rows = [json.loads(line) for line in (EXP / "eval.jsonl").read_text(encoding="utf-8").splitlines() if line]
    last = {}
    for r in rows:                                   # last measurement of each (model, track) wins
        last[(r["label"], r["scene"])] = r
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(models) + 1.1))
    M = np.full((len(models), len(tracks)), np.nan)
    for i, lab in enumerate(models):
        for j, sc in enumerate(tracks):
            r = last.get((lab, sc))
            if r is None:
                ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=GREY)
                continue
            ok = r["clean_laps"] > 0 and r["dep_per_min"] < 2
            M[i, j] = 2 if ok else (1 if r["clean_laps"] > 0 else 0)
            ax.text(j, i, f"{r['clean_laps']} / {r['departures']}", ha="center", va="center", fontsize=6.5)
    from matplotlib.colors import ListedColormap
    ax.imshow(M, cmap=ListedColormap(["#f3b6b0", "#f8dc9c", "#b9e0c0"]), vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(tracks)))
    ax.set_xticklabels(tracks, fontsize=6.5, rotation=25, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(list(models.values()), fontsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("tours propres / sorties de piste en 2 min de conduite  (vert : réussi, orange : partiel, rouge : échec)",
                 fontsize=7.5)
    fig.savefig(FIG / "results.png")


def mountain(snap_dir: Path):
    files = sorted(snap_dir.glob("node*.png"))
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(7.2, 1.6))
    for ax, f in zip(np.atleast_1d(axes), files):
        ax.imshow(Image.open(f)), ax.axis("off")
        node, cte = f.stem.split("_")[:2]
        ax.set_title(f"nœud {node[4:]}, écart {cte[3:]} m", fontsize=7)
    fig.savefig(FIG / "mountain.png")


if __name__ == "__main__":
    import sys
    snap = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report" / "snap"
    pipeline()
    architecture()
    tracks(snap)
    mountain(snap)
    curves({"DriveNet, augmentations fortes": EXP / "kaggle" / "cnn-all-dn-strong_train.json",
            "ResNet18 pré-entraîné (1 image sur 2)": EXP / "kaggle" / "cnn-all-r18-cpu_train.json"})
    order = ["mini_monaco", "mountain_track", "roboracingleague_1", "circuit_launch", "generated_track",
             "warehouse", "warren", "waveshare", "sparkfun_avc", "generated_road"]
    results({"teacher": "Enseignant (référence)", "cnn_multi_v1": "cnn_multi_v1 (3 pistes)",
             "cnn_all_v1": "cnn_all_v1 (5 pistes)", "ens_multi1_all1": "Ensemble multi_v1 + all_v1",
             "cnn_all_dn_strong": "DriveNet aug. fortes", "cnn_all_r18_cpu": "ResNet18 pré-entraîné"}, order)
    print("figures in", FIG)
