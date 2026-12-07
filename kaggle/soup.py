"""
Model fusion by weight averaging ("model soup", Wortsman et al. 2022).

Several runs of train_kaggle.py that start from the SAME weights (ImageNet stem + same
--init-seed head) but see the data in a different order / with other augmentations end in
the same loss basin: averaging their weights gives one network that is usually more
robust than each run, at no extra cost when driving (same size, same speed). An
ensemble (averaging the predictions) would cost N forward passes on the PC CPU.

    python kaggle/soup.py --data /kaggle/input --out /kaggle/working/cnn_all_soup.pt \
        /kaggle/working/cnn_all_v2a.pt /kaggle/working/cnn_all_v2b.pt

Every ingredient, the uniform soup and the greedy soup (ingredients sorted by validation
loss, one added only if the loss on the unseen validation track goes down) are evaluated
on the same validation frames; the best of all is saved.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))     # train_kaggle (the pip package "kaggle" shadows this folder)

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

from donkey.cnn import build_model                   # noqa: E402
from train_kaggle import find_data, load_arrays          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.15)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpts = [torch.load(m, map_location="cpu") for m in args.models]
    meta = ckpts[0]["meta"]
    val_scenes, exclude = set(meta.get("val_scenes", [])), set(meta.get("held_out", [])) - set(meta.get("val_scenes", []))
    folder = find_data(Path(args.data))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    sets = {"unseen": ([], [], []), "seen": ([], [], [])}
    for e in index:
        if e["scene"] in exclude:
            continue
        X, V, Y = load_arrays(folder, e["file"])
        k = "unseen" if e["scene"] in val_scenes else "seen"
        start = 0 if k == "unseen" else int(len(X) * (1 - args.val))
        for lst, a in zip(sets[k], (X, V, Y)):
            lst.append(a[start:])
    sets = {k: [np.concatenate(a) for a in v] for k, v in sets.items() if v[0]}

    @torch.no_grad()
    def evaluate(sd):
        net = build_model(meta)
        net.load_state_dict(sd)
        net.to(dev).eval()
        res = {}
        for k, (X, V, Y) in sets.items():
            se = te = 0.0
            for i in range(0, len(X), 1024):
                x = torch.from_numpy(X[i:i + 1024]).to(dev).permute(0, 3, 1, 2).float() / 255
                v = torch.from_numpy(V[i:i + 1024].astype(np.float32)).to(dev)
                y = torch.from_numpy(Y[i:i + 1024].astype(np.float32)).to(dev)
                s, t, _ = net(x, v)
                se += float(((s[:, 0] - y[:, 0]) ** 2).sum())
                te += float(((t[:, 0] - y[:, 1]) ** 2).sum())
            res[k] = {"steer_rmse": round((se / len(X)) ** 0.5, 4), "throttle_mse": round(te / len(X), 5),
                      "loss": se / len(X) + 0.1 * te / len(X)}   # same score as train_kaggle --select-throttle
        res["score"] = res["seen"]["loss"]           # same rule as train_kaggle --select-on seen
        return res

    def average(sds):
        out = {}
        for k in sds[0]:
            if sds[0][k].is_floating_point():
                out[k] = sum(sd[k].float() for sd in sds) / len(sds)
            else:
                out[k] = sds[0][k].clone()           # e.g. BatchNorm num_batches_tracked
        return out

    results = []
    for path, c in zip(args.models, ckpts):
        results.append((Path(path).stem, c["model"], evaluate(c["model"])))
    sds = [c["model"] for c in ckpts]
    results.append(("uniform_soup", average(sds), evaluate(average(sds))))
    order = sorted(range(len(sds)), key=lambda i: results[i][2]["score"])
    greedy, best = [sds[order[0]]], results[order[0]][2]["score"]
    for i in order[1:]:
        r = evaluate(average(greedy + [sds[i]]))
        if r["score"] < best:
            greedy.append(sds[i])
            best = r["score"]
    results.append((f"greedy_soup_{len(greedy)}", average(greedy), evaluate(average(greedy))))

    print(f"{'model':<24}{'unseen steer RMSE':>19}{'unseen thr MSE':>16}{'seen steer RMSE':>17}")
    for name, _, r in results:
        u = r.get("unseen", {})
        print(f"{name:<24}{str(u.get('steer_rmse')):>19}{str(u.get('throttle_mse')):>16}{r['seen']['steer_rmse']:>17}")
    name, sd, r = min(results, key=lambda t: t[2]["score"])
    torch.save({"model": sd, "meta": dict(meta, soup_of=[Path(m).stem for m in args.models], soup_choice=name,
                                          soup_eval={n: rr for n, _, rr in results})}, args.out)
    print("saved", name, "->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
