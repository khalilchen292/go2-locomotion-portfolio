"""Recompute heading and lateral metrics from the published simulation traces."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from heading_drift_demo import analyze


def summarize(rows):
    ref = rows[0]["heading_rad"]
    steady = [r for r in rows if r["time_s"] >= 2.0]
    drift = analyze(rows)
    return (
        fmean(abs(math.degrees(math.remainder(r["heading_rad"] - ref, math.tau))) for r in steady),
        fmean(abs(r["body_vy_mps"]) for r in steady),
        drift.direct_m,
    )


def main():
    traces = defaultdict(list)
    path = Path(__file__).resolve().parent / "results" / "rollouts.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        for r in csv.DictReader(file):
            key = (int(r["train_seed"]), r["condition"], r["arm"])
            traces[key].append({
                "time_s": float(r["time_s"]),
                "heading_rad": float(r["heading_rad"]),
                "world_vxy_mps": [float(r["world_vx_mps"]), float(r["world_vy_mps"])],
                "body_vy_mps": float(r["body_vy_mps"]),
                "resets_before_sample": int(r["resets_before_sample"]),
            })
    print("train seed | condition    | heading MAE (deg) | mean |vy| (m/s) | net lateral (m)")
    pairs = sorted({(seed, condition) for seed, condition, _ in traces})
    yaw_wins = lateral_wins = 0
    for seed, condition in pairs:
        a, b = [summarize(traces[seed, condition, arm]) for arm in ("A", "B")]
        yaw_wins += b[0] < a[0]
        lateral_wins += b[1] < a[1]
        changes = " | ".join(f"{x:7.4f} -> {y:7.4f}" for x, y in zip(a, b))
        print(f"{seed:>10} | {condition:<12} | {changes}")
    print(f"Lower in B: heading MAE {yaw_wins}/{len(pairs)}; mean |vy| {lateral_wins}/{len(pairs)}.")


if __name__ == "__main__":
    main()
