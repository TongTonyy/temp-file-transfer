#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读取 910C 热点检测三轮实测结果并输出（仅标准库）。"""

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCENES = (
    {
        "key": "congestion",
        "title": "场景一：局部链路拥塞（congestion）",
        "intro": "场景简介：rank0／rank1 组成 HCCL 通信对，连续注入 32 次 64 MiB AllReduce。",
    },
    {
        "key": "burst",
        "title": "场景二：全局突发流量（burst）",
        "intro": "场景简介：全部 16 个 rank 同时注入 32 次 16 MiB AllReduce，形成全局突发。",
    },
)


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def section(title):
    print("\n" + "-" * 78)
    print(title)
    print("-" * 78)


def file_time(path):
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


def default_root():
    # 脚本位于 validation_scripts，结果位于其同级目录 910c_two_experiments_v4。
    return SCRIPT_DIR.parent / "910c_two_experiments_v4"


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取结果文件：{path}；{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"结果文件不是 JSON 对象：{path}")
    return data


def print_run(scene, repeat, path):
    print(f"\n[Run {repeat}/3] {scene['key']}")
    print(f"结果文件读取路径：{path}")
    if not path.is_file():
        print("结果文件：未读取（文件不存在）")
        return None

    data = read_json(path)
    detection = data.get("detection") or {}
    inject = data.get("inject_end") or {}
    t0_event = data.get("t0_event") or {}
    latency = detection.get("delta_ms")

    print(f"结果文件生成时间（按修改时间）：{file_time(path)}")
    print(f"完成训练步数：{data.get('step_count', 0)}/6")
    print(f"异常流量注入时间：{t0_event.get('t0') or '未记录'}")
    print(f"热点检测与响应完成时间：{detection.get('t1') or '未记录'}")
    print(f"热点感知响应耗时：{latency if latency is not None else '未记录'} ms")
    print(
        f"真实注入：{inject.get('actual_calls', '未记录')} 次，"
        f"单次 {t0_event.get('msg_mib', '未记录')} MiB，"
        f"注入耗时 {inject.get('duration_ms', '未记录')} ms，真实 HCCL={inject.get('hccl', False)}"
    )
    print(
        f"热点定位：{detection.get('hotspot_link') or '未记录'} / "
        f"{detection.get('hotspot_op') or '未记录'}"
    )
    print(f"关键路径发现：{detection.get('critical_path') or '未记录'}")
    print(f"原始检测日志：{path.parent / 'detection.log'}")
    return float(latency) if isinstance(latency, (int, float)) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root(), help="910c_two_experiments_v4 目录")
    args = parser.parse_args()
    root = args.root.resolve()

    banner("910C 通信热点识别与关键路径分析——三次实测结果")
    print(f"结果展示时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("实测模型：Qwen3-14B；16 卡；第 4 步注入，即 warmup 第 1～3 步结束后的首个 step。")
    print("响应口径：真实计数器观测、异常检测、热点定位、关键路径分析和响应事件生成。")
    print(f"结果数据根目录：{root / 'results' / 'hotspot'}")

    for scene in SCENES:
        section(scene["title"])
        print(scene["intro"])
        values = []
        for repeat in range(1, 4):
            path = root / "results" / "hotspot" / scene["key"] / f"repeat_{repeat}" / "result.json"
            value = print_run(scene, repeat, path)
            if value is not None:
                values.append(value)

        if values:
            print(
                f"\n{scene['key']} 三次响应耗时汇总：已读取 {len(values)}/3 轮，"
                f"平均值={statistics.fmean(values):.3f} ms，"
                f"最小值={min(values):.3f} ms，最大值={max(values):.3f} ms"
            )
        else:
            print(f"\n{scene['key']} 三次响应耗时汇总：未读取到响应耗时数据")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, PermissionError) as exc:
        print(f"\n错误：{exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\n用户中断执行。", file=sys.stderr)
        sys.exit(130)
