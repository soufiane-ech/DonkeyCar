"""
Evaluate a driver on every track (simulator open), one line per (model, track) in
docs/experiments/eval.jsonl, then a summary table.

    python tools/eval_tracks.py --model models/cnn_all_v2.pt
    python tools/eval_tracks.py --model models/cnn_all_v2.pt --tracks mini_monaco mountain_track
    python tools/eval_tracks.py --teacher            # reference: the autopilot (privileged state)

Per track: drive --minutes (wall clock) from the start line; a departure / collision resets the car.
Reported: clean laps (no departure), best clean lap, departures, mean speed, departures per simulated minute.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ["roboracingleague_1", "circuit_launch", "generated_track", "warehouse", "warren",
         "waveshare", "sparkfun_avc", "generated_road"]
UNSEEN = ["mountain_track", "mini_monaco"]
OUT = ROOT / "docs" / "experiments" / "eval.jsonl"
TEACHER = {"roboracingleague_1": "teacher_fast_v1.json"}
# departure = |cte| above this (m). mountain_track is a two-lane road whose reference line is the
# yellow centre line: the asphalt edge is ~4 m away (|cte| = 3 is still inside the left lane).
CTE_LIMIT = {"mountain_track": 4.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--teacher", action="store_true", help="evaluate the autopilot instead of a CNN")
    ap.add_argument("--tracks", nargs="*", default=UNSEEN + TRAIN)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--throttle-scale", type=float, default=1.0)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    label = args.label or ("teacher" if args.teacher else Path(args.model).stem) + (
        f"_t{args.throttle_scale:g}" if args.throttle_scale != 1.0 else "")
    rows = []
    for scene in args.tracks:
        tmp = ROOT / "docs" / "experiments" / "_eval_tmp.jsonl"
        tmp.unlink(missing_ok=True)
        cmd = [sys.executable, "scripts/run_driver.py", "--scene", scene, "--minutes", str(args.minutes),
               "--json-out", str(tmp), "--label", label, "--quiet",
               "--cte-limit", str(CTE_LIMIT.get(scene, 3.0))]
        if args.teacher:
            prof = ROOT / "models" / "profiles" / TEACHER.get(scene, f"teacher_{scene}.json")
            if not prof.is_file():
                print(f"-- {scene}: no teacher profile, skipped")
                continue
            cmd += ["--profile", str(prof)]
        else:
            cmd += ["--driver", "cnn", "--model", args.model, "--throttle-scale", str(args.throttle_scale)]
        print(f">> {label} on {scene}", flush=True)
        subprocess.call(cmd, cwd=ROOT, stdout=subprocess.DEVNULL)
        if not tmp.is_file():
            print(f"!! {scene}: run failed")
            continue
        r = json.loads(tmp.read_text(encoding="utf-8").strip().splitlines()[-1])
        tmp.unlink()
        sim_min = max(r.get("sim_seconds") or 1.0, 1.0) / 60
        row = {"label": label, "scene": scene, "unseen": scene in UNSEEN, "clean_laps": len(r["clean_laps_s"]),
               "best_clean_lap_s": min(r["clean_laps_s"]) if r["clean_laps_s"] else None,
               "departures": r["departures"] + r["collisions"], "stuck": r["stuck"],
               "dep_per_min": round((r["departures"] + r["collisions"]) / sim_min, 2),
               "mean_speed": r["mean_speed"], "mean_abs_cte": r["mean_abs_cte"],
               "sim_seconds": r.get("sim_seconds"), "laps": r["laps"], "throttle_scale": args.throttle_scale}
        rows.append(row)
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"   clean laps {row['clean_laps']}  best {row['best_clean_lap_s']}  departures {row['departures']}"
              f"  ({row['dep_per_min']}/min)  speed {row['mean_speed']}", flush=True)
    print(f"\n{'track':<20}{'clean':>6}{'best':>8}{'dep':>5}{'dep/min':>9}{'speed':>7}")
    for r in rows:
        print(f"{r['scene']:<20}{r['clean_laps']:>6}{str(r['best_clean_lap_s']):>8}{r['departures']:>5}"
              f"{r['dep_per_min']:>9}{str(r['mean_speed']):>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
