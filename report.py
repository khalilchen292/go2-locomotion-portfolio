"""离线提取 Go2 固定指令评估摘要中的速度、航向和重置次数。"""

import argparse
import json
import math
from pathlib import Path


def heading_deg(angle_rad: float) -> float:
    """弧度转角度：保留正负号，不做显示用的四舍五入。"""
    return math.degrees(angle_rad)


def load_summary(path: Path) -> dict:
    """读取JSON的summary字典；缺失或非字典时抛出ValueError。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

        if (
            not isinstance(data, dict)
            or "summary" not in data
            or not isinstance(data["summary"], dict)
        ):
            raise ValueError("JSON 中缺少有效的summary字典")
        return data["summary"]


def make_row(summary: dict) -> dict:
    """返回seed、vx_mps、heading_deg、resets四个键；缺字段保留KeyError。"""
    return {
        "seed": summary["seed"],
        "vx_mps": summary["mean_body_vx_mps"],
        "heading_deg": heading_deg(summary["gait_diagnostic"]["heading_change_before_last_step_rad"]),
        "resets": summary["reset_count_including_timeout"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="读取一份Go2评估汇总，不运行仿真")
    parser.add_argument("summary_file", type=Path)
    args = parser.parse_args()
    try:
        row = make_row(load_summary(args.summary_file))
    except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as error:
        parser.exit(1, f"读取失败：{error}\n")
    print(
        f"seed={row['seed']}  vx={row['vx_mps']:.3f} m/s  "
        f"heading={row['heading_deg']:.1f} deg  resets={row['resets']}"
    )


if __name__ == "__main__":
    main()
