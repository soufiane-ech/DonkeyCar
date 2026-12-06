"""
Train the multi-track CNN on a GPU (Kaggle). Same network (donkey/cnn.py DriveNet),
same preprocessing and same checkpoint format as scripts/train_cnn.py, so the
resulting .pt drives on the PC with:  run_driver.py --driver cnn --model models/cnn_all_v1.pt

    python kaggle/train_kaggle.py --data /kaggle/input/donkeycar-all --out /kaggle/working/cnn_all_v1.pt
    # DAgger round 2: fine-tune from the first model
    python kaggle/train_kaggle.py --data /kaggle/input/donkeycar-all --init /kaggle/working/cnn_all_v1.pt \
        --epochs 15 --lr 5e-4 --out /kaggle/working/cnn_all_v2.pt

Data = the folder made by tools/pack_kaggle.py: index.json + <session>_v2.npz (X uint8
(N,64,160,3), V speed/5, Y = steering, throttle, brake). If Kaggle extracted an .npz into
a folder, the X.npy / V.npy / Y.npy inside it are read instead.

Everything (images included, ~30 KB/frame) is kept on the GPU when it fits, augmentation
is done on the GPU in batches -> one epoch over ~200 000 frames takes about a minute on a T4/P100.
Every track (scene) is sampled with the same weight; model selection = mean validation loss
over tracks; validation = last 15 % (time-wise) of every session.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn.functional as F                       # noqa: E402

from donkey.cnn import SPEED_SCALE, DriveNet          # noqa: E402


def find_data(root: Path):
    """index.json may be at the top of the Kaggle input folder or one level below."""
    hits = sorted(root.rglob("index.json"))
    if not hits:
        sys.exit(f"no index.json under {root} (upload the folder made by tools/pack_kaggle.py)")
    return hits[0].parent


def load_arrays(folder: Path, name: str):
    f = folder / name
    if f.is_file():
        d = np.load(f)
        return d["X"], d["V"], d["Y"]
    d = folder / Path(name).stem                      # .npz extracted by Kaggle into a folder
    return np.load(d / "X.npy"), np.load(d / "V.npy"), np.load(d / "Y.npy")


def augment(x, y, flip=True, color=True):
    """GPU batch augmentation, x float (B,3,H,W) in [0,1], y (B,3). Same recipe as train_cnn.py."""
    b, dev = len(x), x.device
    x = x * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.7, 1.3) \
        + torch.empty(b, 1, 1, 1, device=dev).uniform_(-0.1, 0.1)          # brightness / contrast
    if flip:                                                                # mirror <-> opposite steering
        m = torch.rand(b, device=dev) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(-1), x)
        y = y.clone()
        y[:, 0] = torch.where(m, -y[:, 0], y[:, 0])
    if color:
        x = x * torch.empty(b, 3, 1, 1, device=dev).uniform_(0.8, 1.2)     # colour cast
        g = x.mean(1, keepdim=True)
        x = g + (x - g) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.5, 1.5)   # saturation
        w = x.shape[-1]                                                     # shadow band (30 %)
        a = torch.randint(0, w - 20, (b, 1), device=dev)
        width = torch.randint(20, w // 2, (b, 1), device=dev)
        cols = torch.arange(w, device=dev)[None]
        band = (cols >= a) & (cols < a + width) & (torch.rand(b, 1, device=dev) < 0.3)
        k = torch.empty(b, 1, device=dev).uniform_(0.4, 0.8)
        x = x * torch.where(band, k, torch.ones_like(k))[:, None, None, :]
        x = x + torch.randn_like(x) * 0.02                                  # sensor noise
    return x.clamp(0, 1), y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input", help="folder containing index.json (searched recursively)")
    ap.add_argument("--out", default="/kaggle/working/cnn_all_v1.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--init", default=None, help="start from this checkpoint (fine-tuning / DAgger round)")
    ap.add_argument("--exclude-scenes", nargs="*", default=["mountain_track", "mini_monaco"],
                    help="never train on these (held-out test tracks)")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

    # ------------------------------------------------------------------ data
    folder = find_data(Path(args.data))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    Xs, Vs, Ys, vals, scenes = [], [], [], [], []
    for e in index:
        if e["scene"] in args.exclude_scenes:
            print(f"  skip {e['session']} (held-out track {e['scene']})")
            continue
        X, V, Y = load_arrays(folder, e["file"])
        n = len(X)
        Xs.append(X), Vs.append(V.astype(np.float32)), Ys.append(Y.astype(np.float32))
        vals.append(np.arange(n) >= n * (1 - args.val))
        scenes.append(np.full(n, e["scene"]))
        print(f"  {e['session']}: {n} frames ({e['scene']})", flush=True)
    X, V, Y = np.concatenate(Xs), np.concatenate(Vs), np.concatenate(Ys)
    is_val, S = np.concatenate(vals), np.concatenate(scenes)
    del Xs
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]
    scene_names = sorted(str(s) for s in set(S))
    for sc in scene_names:
        print(f"  scene {sc}: {int((S[tr] == sc).sum())} train / {int((S[va] == sc).sum())} val")
    cnt = {sc: (S[tr] == sc).sum() for sc in scene_names}
    p_tr = np.array([1.0 / cnt[sc] for sc in S[tr]])       # every track weighs the same
    p_tr /= p_tr.sum()
    min_brake_speed = round(float(np.percentile(V[Y[:, 2] > 0, 0] * SPEED_SCALE, 5)), 2) \
        if (Y[:, 2] > 0).any() else None
    print(f"{len(tr)} train / {len(va)} val frames ({X.nbytes / 1e9:.1f} GB), "
          f"teacher brakes above speed {min_brake_speed}")

    # images on the GPU if they fit (leave ~3 GB for the network), else pinned CPU memory
    on_gpu = dev.type == "cuda" and X.nbytes < torch.cuda.mem_get_info()[0] - 3e9
    Xt = torch.from_numpy(X)
    Xt = Xt.to(dev) if on_gpu else (Xt.pin_memory() if dev.type == "cuda" else Xt)
    Vt, Yt = torch.from_numpy(V).to(dev), torch.from_numpy(Y).to(dev)
    print("images stored on", "GPU" if on_gpu else "CPU")
    del X

    # ------------------------------------------------------------------ model
    model = DriveNet(width=args.width)
    if args.init:
        old = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        kept = {k: v for k, v in old.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(kept, strict=False)
        print(f"initialized {len(kept)}/{len(own)} tensors from {args.init}")
    model.to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = (len(tr) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.15)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pos = max(1.0, float((Y[tr, 2] > 0).sum()))
    brake_w = min(10.0, (len(tr) - pos) / pos)             # braking frames are rare

    def batch(idx, train):
        i = torch.as_tensor(idx, device=Xt.device)
        x = Xt[i].to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        j = torch.as_tensor(idx, device=dev)
        v, y = Vt[j], Yt[j]
        if train:
            x, y = augment(x, y, not args.no_flip, not args.no_color)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            steer, thr, brake_logit = model(x, v)
        steer, thr, brake_logit = steer.float(), thr.float(), brake_logit.float()
        ls = (steer[:, 0] - y[:, 0]) ** 2
        lt = (thr[:, 0] - y[:, 1]) ** 2
        w = 1.0 + (y[:, 2] > 0).float() * (brake_w - 1.0)
        lb = w * (torch.sigmoid(brake_logit[:, 0]) - y[:, 2]) ** 2 * 10.0
        acc = ((brake_logit[:, 0] > 0) == (y[:, 2] > 0)).float()
        return ls, lt, lb, acc

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    for ep in range(args.epochs):
        t = time.time()
        model.train()
        order = rng.choice(tr, len(tr), p=p_tr)
        for k in range(0, len(order), args.batch):
            ls, lt, lb, _ = batch(order[k:k + args.batch], True)
            loss = ls.mean() + 0.5 * lt.mean() + 0.1 * lb.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        sums = {sc: np.zeros(4) for sc in scene_names}
        with torch.no_grad():
            for k in range(0, len(va), 1024):
                idx = va[k:k + 1024]
                parts = batch(idx, False)
                for sc in scene_names:
                    m = torch.as_tensor(S[idx] == sc, device=dev)
                    if m.any():
                        sums[sc] += [float(p[m].sum()) for p in parts]
        per = {sc: sums[sc] / max(1, (S[va] == sc).sum()) for sc in scene_names}
        vs, vt, vb, vacc = (float(np.mean([per[sc][q] for sc in scene_names])) for q in range(4))
        val = vs + 0.5 * vt + 0.1 * vb
        rec = {"epoch": ep + 1, "val_loss": round(val, 5), "val_steer_rmse": round(vs ** 0.5, 4),
               "val_throttle_mse": round(vt, 5), "val_brake_acc": round(vacc, 4),
               "seconds": round(time.time() - t, 1),
               "val_steer_rmse_per_scene": {sc: round(float(per[sc][0]) ** 0.5, 4) for sc in scene_names}}
        history.append(rec)
        tag = ""
        if val < best:
            best, tag = val, "  *saved"
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "meta": {"sessions": [e["session"] for e in index if e["scene"] not in args.exclude_scenes],
                                 "epoch": ep + 1, "brake_mode": "regression", "scenes": scene_names,
                                 "width": float(args.width), "min_brake_speed": min_brake_speed,
                                 "augment": {"flip": not args.no_flip, "color": not args.no_color, "balance": True},
                                 "held_out": list(args.exclude_scenes), "trained_on": "kaggle-gpu",
                                 "val_steer_mse": vs, "val_throttle_mse": vt, "val_brake_acc": vacc}}, out)
        print(f"epoch {ep + 1}/{args.epochs}  loss {val:.4f}  steer RMSE {vs ** 0.5:.3f}  "
              f"brake acc {100 * vacc:.1f}%  [{time.time() - t:.0f} s]{tag}", flush=True)
        print("    steer RMSE per track: " + ", ".join(
            f"{sc} {float(per[sc][0]) ** 0.5:.3f}" for sc in scene_names), flush=True)
    out.with_name(out.stem + "_train.json").write_text(json.dumps(
        {"train": int(len(tr)), "val": int(len(va)), "scenes": scene_names, "history": history}, indent=1))
    print("best model:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
