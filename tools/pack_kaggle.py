"""
Prepare the training data for Kaggle (the simulator stays on this PC; only the
preprocessed arrays are uploaded, as a Kaggle *dataset*).

    # default sessions (current teachers' data, held-out tracks refused)
    python tools/pack_kaggle.py --dataset-id <kaggle-user>/donkeycar-all
    # or an explicit list of sessions
    python tools/pack_kaggle.py data/raw/*_all_noise data/raw/*_all_dagger1 --dataset-id <kaggle-user>/donkeycar-all

What it does, for each session (data/raw/<session>):
  1. builds data/processed/<session>_v2.npz if missing (same preprocess() as driving);
  2. hard-links it into data/kaggle_upload/ (no copy, same disk);
  3. writes data/kaggle_upload/index.json  (file, session, scene, frames)
     and dataset-metadata.json (needed by the kaggle CLI).
Then upload with the printed command (kaggle CLI, token in %USERPROFILE%/.kaggle/kaggle.json).
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from donkey.config import DATA_RAW_DIR, PROJECT_ROOT       # noqa: E402
from donkey.session import validate_session                # noqa: E402
from scripts.train_cnn import load_one, scene_of           # noqa: E402

# Tracks never used for training: they measure generalisation to an unseen track.
# mountain_track: only its "_val_clean" sessions are packed (validation / model selection on Kaggle);
# mini_monaco: never packed (final test).
HELD_OUT = ("mountain_track", "mini_monaco")
VAL_TAG = "_val_clean"
# Default sessions: those labelled by the current (fast) teachers. Older roboracingleague
# sessions (autopilot_noise, dagger1/2: slower teacher; aggr_noise: too aggressive) are left out
# so that one track does not get contradictory labels.
DEFAULT_TAGS = ("_fast_noise", "_fast_dagger1", "_multi_noise", "_multi_dagger1", "_all_noise", "_all_dagger",
                VAL_TAG)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*", help="session folders (default: data/raw sessions with a DEFAULT_TAGS tag)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "kaggle_upload"))
    ap.add_argument("--dataset-id", default=None,
                    help="<kaggle-username>/<dataset-slug>, only for an upload with the kaggle CLI")
    ap.add_argument("--title", default="DonkeyCar multi-track driving data")
    ap.add_argument("--include-held-out", action="store_true", help="also pack mountain_track / mini_monaco")
    args = ap.parse_args()

    paths = [Path(p) for p in args.sessions] or sorted(
        p for p in DATA_RAW_DIR.glob("*") if (p / "meta.json").is_file() and any(t in p.name for t in DEFAULT_TAGS))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index, total = [], 0
    for p in paths:
        scene = scene_of(p)
        if scene in HELD_OUT and not args.include_held_out and not (scene == "mountain_track" and VAL_TAG in p.name):
            print(f"  skip {p.name}: {scene} is a held-out test track")
            continue
        if not validate_session(p, decode_every=200)["ok"]:
            print(f"  skip {p.name}: invalid session")
            continue
        X, _, _ = load_one(p)                                   # builds the cache if needed
        src = p.parent.parent / "processed" / f"{p.name}_v2.npz"
        dst = out / src.name
        if not dst.exists():
            try:
                os.link(src, dst)                               # hard link: no extra disk space
            except OSError:
                shutil.copy2(src, dst)
        index.append({"file": dst.name, "session": p.name, "scene": scene, "frames": int(len(X))})
        total += dst.stat().st_size
        print(f"  {p.name}: {scene}, {len(X)} frames" + ("  (validation only)" if scene in HELD_OUT else ""))

    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    if args.dataset_id:                                         # only needed by the kaggle CLI
        (out / "dataset-metadata.json").write_text(json.dumps(
            {"title": args.title, "id": args.dataset_id, "licenses": [{"name": "CC0-1.0"}]}, indent=1),
            encoding="utf-8")
    scenes = sorted({e["scene"] for e in index})
    print(f"\n{len(index)} sessions, {sum(e['frames'] for e in index)} frames, "
          f"{total / 1e9:.2f} GB, tracks: {', '.join(scenes)}")
    print("\nUpload from the browser: kaggle.com -> Datasets -> New Dataset -> drop every file of", out)
    if args.dataset_id:
        print("or with the kaggle CLI (API token):")
        print("  first upload :  kaggle datasets create  -p", out, "--dir-mode skip")
        print("  next uploads :  kaggle datasets version -p", out, '--dir-mode skip -m "DAgger round"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
