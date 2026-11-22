"""Decompose sideways displacement in a saved Go2 simulation trace."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path


def sideways_components(vx, vy, heading, reference_heading):
    """Return lateral velocity from forward motion, side motion, and directly.

    vx/vy are WORLD planar components, not the two components of a 3-D
    body rotation. Heading determines horizontal forward and left axes.
    """
    c, s = math.cos(heading), math.sin(heading)
    forward, lateral = c * vx + s * vy, -s * vx + c * vy
    delta = heading - reference_heading
    direct = -math.sin(reference_heading) * vx + math.cos(reference_heading) * vy
    return forward * math.sin(delta), lateral * math.cos(delta), direct


@dataclass(frozen=True)
class Drift:
    start_s: float
    end_s: float
    heading_change_rad: float
    forward_term_m: float
    lateral_term_m: float
    direct_m: float


def analyze(rows, start_s=2.0):
    """Integrate over observed intervals only; refuse windows across a reset."""
    samples = []
    for row in rows:
        t, heading = row["time_s"], row["heading_rad"]
        vx, vy = row["world_vxy_mps"]
        if not all(map(math.isfinite, (t, heading, vx, vy))):
            raise ValueError("时间、heading 和世界速度必须有限")
        if samples and t <= samples[-1][0]:
            raise ValueError("时间戳须严格递增")
        samples.append((t, heading, vx, vy, row["resets_before_sample"]))

    window = [sample for sample in samples if sample[0] >= start_s]
    if len(window) < 2:
        raise ValueError("分析窗口至少需要两条采样")
    heading_ref, resets = samples[0][1], samples[0][4]
    if any(sample[4] != resets for sample in window):
        raise ValueError("原始参考朝向到分析窗口之间有 reset，不合并不同回合")

    contributions = [sideways_components(vx, vy, heading, heading_ref)
                     for _, heading, vx, vy, _ in window]
    yaw, displacement = 0.0, [0.0, 0.0, 0.0]
    for a, b, va, vb in zip(window, window[1:], contributions, contributions[1:]):
        dt = b[0] - a[0]
        yaw += math.remainder(b[1] - a[1], math.tau)
        for i in range(3):
            displacement[i] += (va[i] + vb[i]) * dt / 2
    return Drift(window[0][0], window[-1][0], yaw, *displacement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        with args.trace.open(encoding="utf-8") as file:
            report = analyze([json.loads(line) for line in file if line.strip()])
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"无法分析：{error}\n")
    print(f"窗口 {report.start_s:.2f}–{report.end_s:.2f} s；相对开跑朝向定义左正右负。")
    print(f"窗口内累计朝向变化       {math.degrees(report.heading_change_rad):+.2f}°")
    print(f"沿当前朝向前进的侧偏项   {report.forward_term_m:+.3f} m")
    print(f"相对当前朝向侧移的侧偏项 {report.lateral_term_m:+.3f} m")
    print(f"直接积分的总侧偏         {report.direct_m:+.3f} m")
    closure = report.forward_term_m + report.lateral_term_m - report.direct_m
    print(f"两项之和与直接积分的差   {closure:+.2e} m（仅验分解闭合）")


if __name__ == "__main__":
    main()
