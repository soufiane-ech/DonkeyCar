"""
PC side of the all-tracks pipeline: for every training track, tune a teacher if it has
none, then record driving data. Runs unattended, one track after the other (simulator open).

    # round 1: teacher drives with steering noise (recoveries), 10 min per new track
    python tools/collect_all.py --phase noise
    # round 2 (DAgger): the CNN trained on Kaggle drives, the teacher labels every frame
    python tools/collect_all.py --phase dagger --model models/cnn_all_v2.pt --tag all_dagger1
    # validation-only data on mountain_track (clean teacher driving, never trained on):
    # Kaggle uses it to keep the epoch that generalises best to an unseen track
    python tools/collect_all.py --phase val --minutes 4

Training tracks = TRAIN_TRACKS; mountain_track (validation only) and mini_monaco (final
test, never recorded) are held out to measure generalisation. Tracks that already have multi-track data
(roboracingleague_1, circuit_launch, generated_track) are skipped in the noise phase.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ROOT / "models" / "profiles"
TRAIN_TRACKS = ["roboracingleague_1", "circuit_launch", "generated_track",
                "generated_road", "warehouse", "sparkfun_avc", "waveshare", "warren"]
HELD_OUT = ["mountain_track", "mini_monaco"]
HAVE_DATA = {"roboracingleague_1", "circuit_launch", "generated_track"}   # *_multi_noise sessions exist
EXISTING_TEACHER = {"roboracingleague_1": "teacher_fast_v1.json"}         # others: teacher_<scene>.json
GENERIC = PROFILES / "teacher_circuit_launch.json"    # start point of the tuning (finished an unseen track)
VAL_TRACKS = ["mountain_track"]                        # recorded for validation only (--phase val)
CTE_MAX = {"waveshare": 3.0}                           # tiny track: the teacher cuts corners more


def run(cmd):
    print("\n>>", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=ROOT)


def teacher_profile(scene: str, evals: int) -> Path:
    p = PROFILES / EXISTING_TEACHER.get(scene, f"teacher_{scene}.json")
    if not p.is_file():
        run([sys.executable, "tools/tune_teacher.py", "--scene", scene, "--tag", scene,
             "--init", GENERIC, "--max-evals", evals, "--cte-max", CTE_MAX.get(scene, 2.2)])
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["noise", "dagger", "val"], required=True)
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--minutes", type=float, default=10, help="recording time per track")
    ap.add_argument("--tune-evals", type=int, default=20, help="teacher tuning budget per new track")
    ap.add_argument("--model", default=None, help="CNN driving in the dagger phase")
    ap.add_argument("--tag", default=None, help="session tag (default all_noise / all_dagger1)")
    args = ap.parse_args()
    args.tracks = args.tracks or (VAL_TRACKS if args.phase == "val" else TRAIN_TRACKS)
    bad = [t for t in args.tracks if t in HELD_OUT and not (args.phase == "val" and t in VAL_TRACKS)]
    if bad:
        sys.exit(f"{bad} are held-out test tracks: never record them for training")
    if args.phase == "dagger" and not args.model:
        sys.exit("--model is required for the dagger phase")
    tag = args.tag or {"noise": "all_noise", "dagger": "all_dagger1", "val": "val_clean"}[args.phase]

    done = []
    for scene in args.tracks:
        if args.phase == "noise" and scene in HAVE_DATA:
            print(f"-- {scene}: multi-track data already recorded, skipped")
            continue
        prof = teacher_profile(scene, args.tune_evals)
        if not prof.is_file():
            print(f"!! {scene}: no valid teacher (tuning failed), skipped")
            continue
        cmd = [sys.executable, "scripts/run_driver.py", "--scene", scene, "--profile", prof,
               "--record", "--tag", tag, "--minutes", args.minutes,
               "--json-out", "docs/experiments/collect_all.jsonl", "--label", f"{tag}_{scene}"]
        if args.phase == "noise":
            cmd.append("--noise")
        elif args.phase == "dagger":
            cmd += ["--driver", "cnn", "--model", args.model]
        if run(cmd) == 0:
            done.append(scene)
    print("\nrecorded:", ", ".join(done) or "nothing")
    print("next: python tools/pack_kaggle.py   (then upload data/kaggle_upload/ on kaggle.com)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
