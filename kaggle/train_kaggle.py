"""
Train the multi-track CNN on a GPU (Kaggle). Same preprocessing and checkpoint format as
scripts/train_cnn.py, so the resulting .pt drives on the PC with:
    run_driver.py --driver cnn --model models/cnn_all_v2.pt

    python kaggle/train_kaggle.py --data /kaggle/input --out /kaggle/working/cnn_all_v2.pt
    # DAgger round: fine-tune from the previous model
    python kaggle/train_kaggle.py --init /kaggle/working/cnn_all_v2.pt --epochs 15 --lr 5e-4 \
        --out /kaggle/working/cnn_all_v3.pt

Data = the folder made by tools/pack_kaggle.py: index.json + <session>_v2.npz (X uint8
(N,64,160,3), V speed/5, Y = steering, throttle, brake). If Kaggle extracted an .npz into
a folder, the X.npy / V.npy / Y.npy inside it are read instead.

What is done against over-fitting to the training tracks (v1 did not generalise):
  * network "r18l2" (donkey/cnn.py DriveNetR): ImageNet-pretrained ResNet18 stem, every image
    standardised -> generic edge / line features instead of features learnt on 5 tracks;
  * strong augmentation on the GPU: colour (channel swap, grey, colour cast, saturation),
    lighting (brightness, contrast, shadows, low-frequency texture on the ground), geometry
    (small zoom / rotation / vertical shift: camera height and pitch differ), blur, cut-out;
  * every track has the same weight, weight decay, dropout, and an exponential moving average
    of the weights (EMA, the saved model) which is smoother and generalises better;
  * mountain_track (--val-scenes) is never trained on: its error is printed every epoch to follow
    generalisation. The epoch is chosen on the training tracks' validation frames (--select-on seen):
    choosing it on mountain_track stopped training after 2-5 epochs and the under-fitted models
    drove badly everywhere. The final choice between models is made by DRIVING on mountain_track
    (tools/eval_tracks.py); mini_monaco stays the final, untouched test.
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
import torch.nn.functional as F                       # noqa: E402

from donkey.cnn import SPEED_SCALE, DriveNet, DriveNetR   # noqa: E402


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


def _u(b, dev, lo, hi, *shape):
    return torch.empty(b, *shape, device=dev).uniform_(lo, hi)


def augment(x, y, flip=True, color=True, strong=True):
    """GPU batch augmentation, x float (B,3,H,W) in [0,1], y (B,3)."""
    b, dev = len(x), x.device
    _, _, h, w = x.shape
    if strong:                                    # geometry: zoom / rotation / vertical shift (p=0.6)
        ang = _u(b, dev, -4, 4) * math.pi / 180
        sc = _u(b, dev, 0.9, 1.12)
        ty = _u(b, dev, -0.12, 0.12)
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([cos, -sin * h / w, torch.zeros_like(ty)], 1),
                             torch.stack([sin * w / h, cos, ty], 1)], 1)
        g = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                          padding_mode="border", align_corners=False)
        x = torch.where((torch.rand(b, device=dev) < 0.6)[:, None, None, None], g, x)
    x = x * _u(b, dev, 0.6, 1.4, 1, 1, 1) + _u(b, dev, -0.15, 0.15, 1, 1, 1)   # contrast / brightness
    if flip:                                                                    # mirror <-> opposite steering
        m = torch.rand(b, device=dev) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(-1), x)
        y = y.clone()
        y[:, 0] = torch.where(m, -y[:, 0], y[:, 0])
    if color:
        x = x * _u(b, dev, 0.75, 1.25, 3, 1, 1)                                 # colour cast
        gm = x.mean(1, keepdim=True)
        x = gm + (x - gm) * _u(b, dev, 0.3, 1.7, 1, 1, 1)                       # saturation
        a = torch.randint(0, w - 20, (b, 1), device=dev)                        # shadow band (30 %)
        bw = torch.randint(20, w // 2, (b, 1), device=dev)
        cols = torch.arange(w, device=dev)[None]
        band = (cols >= a) & (cols < a + bw) & (torch.rand(b, 1, device=dev) < 0.3)
        k = _u(b, dev, 0.4, 0.8, 1)
        x = x * torch.where(band, k, torch.ones_like(k))[:, None, None, :]
    if strong:
        # channel permutation (a red track looks blue...) p=0.3, grey p=0.15
        perms = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], device=dev)
        p = perms[torch.randint(0, 6, (b,), device=dev)]
        p[torch.rand(b, device=dev) >= 0.3] = perms[0]
        x = torch.gather(x, 1, p[:, :, None, None].expand(-1, -1, h, w))
        grey = (torch.rand(b, device=dev) < 0.15)[:, None, None, None]
        x = torch.where(grey, x.mean(1, keepdim=True).expand_as(x), x)
        # low-frequency texture / lighting blotches (different floors and lighting) p=0.5
        tex = F.interpolate(torch.randn(b, 3, 4, 10, device=dev), size=(h, w), mode="bicubic", align_corners=False)
        amp = _u(b, dev, 0.03, 0.15, 1, 1, 1) * (torch.rand(b, 1, 1, 1, device=dev) < 0.5)
        x = x + tex * amp
        # blur p=0.2
        bl = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where((torch.rand(b, device=dev) < 0.2)[:, None, None, None], bl, x)
        # cut-out: one random rectangle of random colour, p=0.4
        rh, rw = torch.randint(6, h // 3, (b, 1), device=dev), torch.randint(10, w // 4, (b, 1), device=dev)
        r0 = (torch.rand(b, 1, device=dev) * (h - rh)).long()
        c0 = (torch.rand(b, 1, device=dev) * (w - rw)).long()
        rows, cols = torch.arange(h, device=dev)[None], torch.arange(w, device=dev)[None]
        box = (((rows >= r0) & (rows < r0 + rh))[:, :, None] & ((cols >= c0) & (cols < c0 + rw))[:, None, :])
        box = box & (torch.rand(b, 1, 1, device=dev) < 0.4)
        x = torch.where(box[:, None], torch.rand(b, 3, 1, 1, device=dev).expand_as(x), x)
    x = x + torch.randn_like(x) * 0.02                                         # sensor noise
    return x.clamp(0, 1), y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input", help="folder containing index.json (searched recursively)")
    ap.add_argument("--out", default="/kaggle/working/cnn_all_v2.pt")
    ap.add_argument("--arch", choices=["r18l2", "drivenet"], default="r18l2")
    ap.add_argument("--no-pretrained", action="store_true", help="r18l2 from scratch (no ImageNet weights)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=0.3, help="pretrained stem lr = lr x this")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of the saved weights (0 = off)")
    ap.add_argument("--val", type=float, default=0.15, help="last fraction of each training session")
    ap.add_argument("--width", type=float, default=1.0, help="drivenet only")
    ap.add_argument("--init", default=None, help="start from this checkpoint (fine-tuning / DAgger round)")
    ap.add_argument("--exclude-scenes", nargs="*", default=["mini_monaco"],
                    help="never used at all (final test track)")
    ap.add_argument("--val-scenes", nargs="*", default=["mountain_track"],
                    help="never trained on, only used to choose the best epoch (generalisation)")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--no-strong", action="store_true", help="v1 augmentation only")
    ap.add_argument("--stride", type=int, default=1, help="keep 1 frame out of N (low-RAM machines)")
    ap.add_argument("--select-on", choices=["seen", "unseen"], default="seen",
                    help="epoch selection: validation frames of the training tracks (default) or the unseen track. "
                         "Selecting on the unseen track stopped training too early (under-fitted models drove badly)")
    ap.add_argument("--select-throttle", type=float, default=0.1,
                    help="weight of the throttle error in the epoch-selection score (steering weight = 1)")
    ap.add_argument("--seed", type=int, default=0, help="data order / augmentation")
    ap.add_argument("--init-seed", type=int, default=0,
                    help="initial weights of the head: keep it equal across runs that will be averaged (soup)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

    # ------------------------------------------------------------------ data
    folder = find_data(Path(args.data))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    keep = [e for e in index if e["scene"] not in args.exclude_scenes]
    for e in index:
        if e not in keep:
            print(f"  skip {e['session']} (test track {e['scene']})")
    total = sum(len(range(0, e["frames"], args.stride)) for e in keep)
    X, pos = None, 0                              # filled in place: no 2x memory peak
    Vs, Ys, vals, scenes, used = [], [], [], [], []
    for e in keep:
        Xe, V, Y = load_arrays(folder, e["file"])
        Xe, V, Y = Xe[::args.stride], V[::args.stride], Y[::args.stride]
        n = len(Xe)
        if X is None:
            X = np.empty((total,) + Xe.shape[1:], np.uint8)
        X[pos:pos + n] = Xe
        pos += n
        del Xe
        Vs.append(V.astype(np.float32)), Ys.append(Y.astype(np.float32))
        unseen = e["scene"] in args.val_scenes
        vals.append(np.ones(n, bool) if unseen else np.arange(n) >= n * (1 - args.val))
        scenes.append(np.full(n, e["scene"]))
        used.append(e["session"])
        print(f"  {e['session']}: {n} frames ({e['scene']}{', VALIDATION ONLY' if unseen else ''})", flush=True)
    X, V, Y = X[:pos], np.concatenate(Vs), np.concatenate(Ys)
    is_val, S = np.concatenate(vals), np.concatenate(scenes)
    tr, va = np.where(~is_val)[0], np.where(is_val)[0]
    scene_names = sorted(str(s) for s in set(S))
    train_scenes = [sc for sc in scene_names if sc not in args.val_scenes]
    unseen_scenes = [sc for sc in scene_names if sc in args.val_scenes]
    for sc in scene_names:
        print(f"  scene {sc}: {int((S[tr] == sc).sum())} train / {int((S[va] == sc).sum())} val")
    if unseen_scenes:
        print("model selection on UNSEEN track(s):", ", ".join(unseen_scenes))
    else:
        print("WARNING: no data of", args.val_scenes, "-> model selection on the training tracks' validation "
              "(cannot measure generalisation; see kaggle/README.md)")
    cnt = {sc: (S[tr] == sc).sum() for sc in train_scenes}
    p_tr = np.array([1.0 / cnt[sc] for sc in S[tr]])       # every track weighs the same
    p_tr /= p_tr.sum()
    brk = (Y[tr, 2] > 0)
    min_brake_speed = round(float(np.percentile(V[tr][brk, 0] * SPEED_SCALE, 5)), 2) if brk.any() else None
    print(f"{len(tr)} train / {len(va)} val frames ({X.nbytes / 1e9:.1f} GB), "
          f"teacher brakes above speed {min_brake_speed}")

    # images on the GPU if they fit (leave ~4 GB for the network), else pinned CPU memory
    on_gpu = dev.type == "cuda" and X.nbytes < torch.cuda.mem_get_info()[0] - 4e9
    Xt = torch.from_numpy(X)
    Xt = Xt.to(dev) if on_gpu else (Xt.pin_memory() if dev.type == "cuda" else Xt)
    Vt, Yt = torch.from_numpy(V).to(dev), torch.from_numpy(Y).to(dev)
    print("images stored on", "GPU" if on_gpu else "CPU")
    del X

    # ------------------------------------------------------------------ model
    torch.manual_seed(args.init_seed)            # same starting point for every run of a soup
    if args.arch == "r18l2":
        model = DriveNetR()
        if not args.init and not args.no_pretrained:
            print(f"ImageNet weights: {model.load_imagenet()} tensors copied into the ResNet18 stem")
    else:
        model = DriveNet(width=args.width)
    if args.init:
        old = torch.load(args.init, map_location="cpu")["model"]
        own = model.state_dict()
        kept = {k: v for k, v in old.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(kept, strict=False)
        print(f"initialized {len(kept)}/{len(own)} tensors from {args.init}")
    model.to(dev)
    torch.manual_seed(args.seed)
    print(f"network {args.arch}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": rest, "lr": args.lr}]
    if bb:
        groups.append({"params": bb, "lr": args.lr * args.backbone_lr})
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps_per_epoch = (len(tr) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups],
                                                total_steps=args.epochs * steps_per_epoch, pct_start=0.15)
    ema = copy.deepcopy(model).eval() if args.ema > 0 else model
    for p in ema.parameters():
        p.requires_grad_(False)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pos = max(1.0, float(brk.sum()))
    brake_w = min(10.0, (len(tr) - pos) / pos)             # braking frames are rare

    def batch(net, idx, train):
        i = torch.as_tensor(idx, device=Xt.device)
        x = Xt[i].to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        j = torch.as_tensor(idx, device=dev)
        v, y = Vt[j], Yt[j]
        if train:
            x, y = augment(x, y, not args.no_flip, not args.no_color, not args.no_strong)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            steer, thr, brake_logit = net(x, v)
        steer, thr, brake_logit = steer.float(), thr.float(), brake_logit.float()
        ls = (steer[:, 0] - y[:, 0]) ** 2
        lt = (thr[:, 0] - y[:, 1]) ** 2
        w = 1.0 + (y[:, 2] > 0).float() * (brake_w - 1.0)
        lb = w * (torch.sigmoid(brake_logit[:, 0]) - y[:, 2]) ** 2 * 10.0
        acc = ((brake_logit[:, 0] > 0) == (y[:, 2] > 0)).float()
        return ls, lt, lb, acc

    @torch.no_grad()
    def ema_update():
        if ema is model:
            return
        d = args.ema
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    for ep in range(args.epochs):
        t = time.time()
        model.train()
        order = rng.choice(tr, len(tr), p=p_tr)
        for k in range(0, len(order), args.batch):
            ls, lt, lb, _ = batch(model, order[k:k + args.batch], True)
            loss = ls.mean() + 0.5 * lt.mean() + 0.1 * lb.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update()
        ema.eval()
        sums = {sc: np.zeros(4) for sc in scene_names}
        with torch.no_grad():
            for k in range(0, len(va), 1024):
                idx = va[k:k + 1024]
                parts = batch(ema, idx, False)
                for sc in scene_names:
                    m = torch.as_tensor(S[idx] == sc, device=dev)
                    if m.any():
                        sums[sc] += [float(p[m].sum()) for p in parts]
        per = {sc: sums[sc] / max(1, (S[va] == sc).sum()) for sc in scene_names}

        def mean_over(names):
            return [float(np.mean([per[sc][q] for sc in names])) for q in range(4)]

        seen, unseen = mean_over(train_scenes), (mean_over(unseen_scenes) if unseen_scenes else None)
        sel = unseen if (unseen and args.select_on == "unseen") else seen
        val = sel[0] + args.select_throttle * sel[1]      # steering error decides (generalisation)
        rec = {"epoch": ep + 1, "val_loss": round(val, 5),
               "seen_steer_rmse": round(seen[0] ** 0.5, 4), "seen_throttle_mse": round(seen[1], 5),
               "unseen_steer_rmse": round(unseen[0] ** 0.5, 4) if unseen else None,
               "unseen_throttle_mse": round(unseen[1], 5) if unseen else None,
               "val_brake_acc": round(sel[3], 4), "seconds": round(time.time() - t, 1),
               "steer_rmse_per_scene": {sc: round(float(per[sc][0]) ** 0.5, 4) for sc in scene_names}}
        history.append(rec)
        tag = ""
        if val < best:
            best, tag = val, "  *saved"
            torch.save({"model": {k: v.detach().float().cpu() for k, v in ema.state_dict().items()},
                        "meta": {"arch": args.arch if args.arch == "r18l2" else None,
                                 "sessions": used, "epoch": ep + 1, "brake_mode": "regression",
                                 "scenes": train_scenes, "val_scenes": unseen_scenes,
                                 "width": float(args.width), "min_brake_speed": min_brake_speed,
                                 "augment": {"flip": not args.no_flip, "color": not args.no_color,
                                             "strong": not args.no_strong, "balance": True},
                                 "held_out": list(args.exclude_scenes) + unseen_scenes, "trained_on": "kaggle-gpu",
                                 "pretrained": args.arch == "r18l2" and not args.no_pretrained,
                                 "val_steer_mse": sel[0], "val_throttle_mse": sel[1], "val_brake_acc": sel[3]}}, out)
        msg = f"epoch {ep + 1}/{args.epochs}  seen steer RMSE {seen[0] ** 0.5:.3f}"
        if unseen:
            msg += f"  | UNSEEN steer RMSE {unseen[0] ** 0.5:.3f} throttle MSE {unseen[1]:.4f}"
        print(f"{msg}  [{time.time() - t:.0f} s]{tag}", flush=True)
        print("    steer RMSE per track: " + ", ".join(
            f"{sc} {float(per[sc][0]) ** 0.5:.3f}" for sc in scene_names), flush=True)
    out.with_name(out.stem + "_train.json").write_text(json.dumps(
        {"train": int(len(tr)), "val": int(len(va)), "scenes": scene_names, "history": history}, indent=1))
    print("best model:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
