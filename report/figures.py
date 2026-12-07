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
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 220, "savefig.bbox": "tight"})
# paper style: grey levels only (box fills); text and lines in black
BLUE, ORANGE, GREEN, GREY, RED = "#ffffff", "#e6e6e6", "#cfcfcf", "#f2f2f2", "#000000"
TRAIN = ["roboracingleague_1", "circuit_launch", "generated_track", "warehouse", "warren",
         "waveshare", "sparkfun_avc", "generated_road"]


def box(ax, x, y, w, h, text, color, fs=8):
    fill = "#ffffff" if color == RED else color
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0", fc=fill, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="black")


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


def _block3d(ax, x, yc, w, h, d, fc):
    """Feature map drawn as a cuboid: front face = image plane (w ~ width, h ~ height),
    depth (receding up-right) = number of channels."""
    dx, dy = d * 0.6, d * 0.45
    y = yc - h / 2
    front = plt.Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=fc, ec="black", lw=0.6)
    top = plt.Polygon([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)],
                      fc="#f2f2f2", ec="black", lw=0.6)
    side = plt.Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                       fc="#bdbdbd", ec="black", lw=0.6)
    for p in (top, side, front):
        ax.add_patch(p)
    return x + w + dx, y + h + dy, y


def architecture():
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    ax.set_xlim(-0.3, 31.0), ax.set_ylim(-2.2, 3.0), ax.axis("off")
    yc = 0.25
    maps = [("entrée", "3x64x160", 3, 64, 160, "#ffffff"),
            ("conv 5x5|pas 2", "24x32x80", 24, 32, 80, "#e6e6e6"),
            ("conv 5x5|pas 2", "32x16x40", 32, 16, 40, "#e6e6e6"),
            ("conv 3x3|pas 2", "48x8x20", 48, 8, 20, "#e6e6e6"),
            ("conv 3x3|pas 1", "64x8x20", 64, 8, 20, "#e6e6e6"),
            ("conv 3x3|pas 1", "64x8x20", 64, 8, 20, "#e6e6e6")]
    x, prev_right = 0.0, None
    for lab, size, c, h, w, fc in maps:
        bw, bh, bd = 0.25 * np.sqrt(w), 0.25 * np.sqrt(h), 0.25 + 0.018 * c
        if prev_right is not None:
            arrow(ax, (prev_right + 0.05, yc), (x - 0.05, yc))
        right, top, bottom = _block3d(ax, x, yc, bw, bh, bd, fc)
        cx = (x + right) / 2
        ax.text(cx, 2.05, lab.replace("|", "\n"), ha="center", va="bottom", fontsize=6.5)
        ax.text(cx, -1.45, size, ha="center", va="top", fontsize=6.5)
        prev_right, x = right, right + 0.75
    ax.text(5.0, -2.05, "chaque convolution : normalisation de lot + ReLU", ha="left", va="top",
            fontsize=6.3, style="italic")
    fx = x + 0.6
    ax.add_patch(plt.Rectangle((fx, yc - 1.1), 0.22, 2.2, fc="#f2f2f2", ec="black", lw=0.6))
    ax.add_patch(plt.Rectangle((fx, yc - 1.1), 0.22, 0.18, fc="black", ec="black", lw=0.6))
    arrow(ax, (prev_right + 0.05, yc), (fx - 0.05, yc))
    ax.text(fx + 0.11, 2.05, "aplatir\n+ vitesse", ha="center", va="bottom", fontsize=6.5)
    ax.text(fx + 0.11, -1.45, "10 241", ha="center", va="top", fontsize=6.5)
    ax.annotate("v / 5", xy=(fx + 0.24, yc - 1.0), xytext=(fx + 0.7, yc - 1.15), fontsize=6.5, va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
    d1 = fx + 2.9
    ax.add_patch(plt.Rectangle((d1, yc - 0.75), 0.22, 1.5, fc="#cfcfcf", ec="black", lw=0.6))
    arrow(ax, (fx + 0.3, yc), (d1 - 0.05, yc))
    ax.text(d1 + 0.11, 2.05, "dense 100\nReLU", ha="center", va="bottom", fontsize=6.5)
    ax.text(d1 + 0.11, -1.45, "100", ha="center", va="top", fontsize=6.5)
    d2 = d1 + 3.4
    ax.add_patch(plt.Rectangle((d2, yc - 0.45), 0.22, 0.9, fc="#cfcfcf", ec="black", lw=0.6))
    arrow(ax, (d1 + 0.3, yc), (d2 - 0.05, yc))
    ax.text(d2 + 0.11, 2.05, "dense 50\nReLU", ha="center", va="bottom", fontsize=6.5)
    ax.text(d2 + 0.11, -1.45, "50", ha="center", va="top", fontsize=6.5)
    ox = d2 + 1.6
    heads = ["direction d (tanh)", "accélération a (sigmoïde)", "frein b (sigmoïde)"]
    for k, name in enumerate(heads):
        yy = yc + 0.85 - k * 0.85
        ax.add_patch(plt.Rectangle((ox, yy - 0.25), 7.2, 0.5, fc="white", ec="black", lw=0.6))
        ax.text(ox + 3.6, yy, name, ha="center", va="center", fontsize=6.3)
        ax.add_patch(FancyArrowPatch((d2 + 0.3, yc), (ox - 0.05, yy), arrowstyle="-|>", mutation_scale=8,
                                     lw=0.7, color="black"))
    ax.text(ox + 3.6, 2.05, "dense 3", ha="center", va="bottom", fontsize=6.5)
    ax.text(ox + 3.6, -1.45, "3 commandes", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-0.3, ox + 7.4)
    fig.savefig(FIG / "architecture.png")


def preprocessing():
    """Raw 320x240 frame -> crop rows 80-215 -> 64x160 network input."""
    raw = ROOT / "data" / "raw"
    sess = sorted(p for p in raw.glob("*_generated_track_*") if (p / "images").is_dir())
    files = sorted((sess[0] / "images").glob("*.png"))
    img = Image.open(files[min(len(files) - 1, 600)]).convert("RGB")
    crop = img.crop((0, 80, 320, 215))
    small = crop.resize((160, 64), Image.BILINEAR)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.75), gridspec_kw={"width_ratios": [320, 320, 160 * 1.6]})
    axes[0].imshow(img)
    axes[0].add_patch(plt.Rectangle((0, 80), 319, 135, fill=False, ec="white", lw=1.2, ls="--"))
    axes[0].set_title("caméra 320x240", fontsize=7.5)
    axes[1].imshow(crop)
    axes[1].set_title("recadrage lignes 80-215 (320x135)", fontsize=7.5)
    axes[2].imshow(small)
    axes[2].set_title("entrée du réseau 160x64", fontsize=7.5)
    for a in axes:
        a.set_xticks([]), a.set_yticks([])
    fig.savefig(FIG / "preprocessing.png")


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
        col = "black"
        ax.set_title(f"{sc}\n({role})", fontsize=6.5, color=col)
    fig.savefig(FIG / "tracks.png")


def curves(runs: dict):
    """Training curves: steering RMSE on training-track validation vs unseen track, per epoch."""
    fig, axes = plt.subplots(1, len(runs), figsize=(7.2, 2.3), sharey=True)
    for ax, (title, path) in zip(np.atleast_1d(axes), runs.items()):
        h = json.loads(Path(path).read_text())["history"]
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["seen_steer_rmse"] for r in h], "-o", ms=3, color="black", label="pistes d'entraînement (validation)")
        ax.plot(ep, [r["unseen_steer_rmse"] for r in h], "--s", ms=3, color="#777777", label="mountain_track (jamais vue)")
        best = int(np.argmin([r["unseen_steer_rmse"] for r in h]))
        ax.axvline(ep[best], color="#777777", ls=":", lw=1)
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
    ax.imshow(M, cmap=ListedColormap(["#ffffff", "#d9d9d9", "#a6a6a6"]), vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(tracks)))
    ax.set_xticklabels(tracks, fontsize=6.5, rotation=25, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(list(models.values()), fontsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("tours propres / sorties de piste en 2 min de conduite  (gris foncé : réussi, gris clair : partiel, blanc : échec)",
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
    preprocessing()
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
