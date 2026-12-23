#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""输出两个模型人工选定策略与通信优化策略的三轮实测结果（仅标准库）。"""

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
STRATEGIES = {
    "p1t4d4z1sp1offb2": {"pp": 1, "tp": 4, "dp": 4, "micro": 2},
    "p2t2d4z1sp1offb1": {"pp": 2, "tp": 2, "dp": 4, "micro": 1},
}
CHECKPOINTS = {
    "qwen3-1p7b": {
        "p1t4d4z1sp1offb2": "qwen3_1point7b_mcore-1PP4TP4DP",
        "p2t2d4z1sp1offb1": "qwen3_1point7b_mcore-2TP4DP",
    },
    "qwen3-14b": {
        "p1t4d4z1sp1offb2": "qwen3_mcore-4TP4DP",
        "p2t2d4z1sp1offb1": "qwen3_mcore-2TP4DP",
    },
}
MODELS = (
    {
        "key": "qwen3-1p7b",
        "name": "Qwen3-1.7B",
        "manual": "p1t4d4z1sp1offb2",
        "optimized": "p2t2d4z1sp1offb1",
        "manual_reason": "模型较小，人工优先选择无流水线、结构简单且容易复现的 PP1／TP4 配置。",
        "optimized_reason": "多目标决策中优先降低通信开销，选用 PP2／TP2／DP4 与 micro batch 1 的组合。",
    },
    {
        "key": "qwen3-14b",
        "name": "Qwen3-14B",
        "manual": "p2t2d4z1sp1offb1",
        "optimized": "p1t4d4z1sp1offb2",
        "manual_reason": "模型较大，人工初始阶段优先考虑显存可行性，采用 PP2 与较小 micro batch。",
        "optimized_reason": "多目标决策中优先降低通信开销，选用 PP1／TP4／DP4 与 micro batch 2 的组合。",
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


def default_root():
    # 脚本位于 validation_scripts，结果位于其同级目录 910c_two_experiments_v4。
    return SCRIPT_DIR.parent / "910c_two_experiments_v4"


def file_time(path):
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


def read_run(root, model, strategy, repeat):
    path = root / "results" / "comm" / model / strategy / f"repeat_{repeat}" / "result.json"
    if not path.is_file():
        raise ValueError(f"缺少结果文件：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 {path}：{exc}") from exc

    steps = data.get("steps") or []
    if len(steps) != 6:
        raise ValueError(f"结果文件未包含 6 个 step：{path}")

    parsed = []
    for row in steps:
        step_ms = float(row["step_time_ms"])
        comm_ms = float(row["comm_time_ms"])
        if step_ms <= 0 or comm_ms <= 0:
            raise ValueError(f"结果含非正 step／通信时间：{path}")
        parsed.append((int(row["step"]), step_ms, comm_ms))
    parsed.sort()

    total_step = sum(row[1] for row in parsed)
    total_comm = sum(row[2] for row in parsed)
    return {
        "path": path,
        "mtime": file_time(path),
        "repeat": repeat,
        "total_step_ms": total_step,
        "total_comm_ms": total_comm,
        "overhead_pct": total_comm / total_step * 100,
    }


def load_three_runs(root, model, strategy):
    return [read_run(root, model, strategy, repeat) for repeat in range(1, 4)]


def print_strategy(root, model_info, strategy, title, reason):
    section(title)
    config = STRATEGIES[strategy]
    print(f"策略标识：{strategy}")
    print(f"选择说明：{reason}")
    print(
        f"并行配置：PP={config['pp']}，TP={config['tp']}，DP={config['dp']}，"
        f"ZeRO-1，SP=on，recompute=off，micro_batch={config['micro']}"
    )
    print("固定条件：16 卡，global batch=1024，序列长度=4096，BF16，每轮 6 步，无异常注入。")
    print(f"模型权重：/root/MindSpeed-LLM/model_weights/{CHECKPOINTS[model_info['key']][strategy]}")

    runs = load_three_runs(root, model_info["key"], strategy)
    for run in runs:
        print(f"\n[Run {run['repeat']}/3] 结果文件：{run['path']}")
        print(f"结果文件生成时间（按修改时间）：{run['mtime']}")
        print(
            f"总 step 时间={run['total_step_ms']:.3f} ms（{run['total_step_ms'] / 1000:.3f} s）；"
            f"总通信时间={run['total_comm_ms']:.3f} ms（{run['total_comm_ms'] / 1000:.3f} s）；"
            f"通信占比={run['overhead_pct']:.3f}%"
        )
    return runs


def print_model(root, model_info):
    banner(f"{model_info['name']}：通信策略寻优结果")
    print("决策方法：多目标优化决策，通信优化优先；以下展示人工选定策略与优化后选定策略。")
    print("统计口径：每轮包含 warmup 第 1～3 步；单轮占比=6 步总通信时间／6 步总 step 时间。")

    manual_runs = print_strategy(
        root, model_info, model_info["manual"], "人工选定的基准策略：三次实测", model_info["manual_reason"]
    )
    optimized_runs = print_strategy(
        root, model_info, model_info["optimized"], "通信优化后的选定策略：三次实测", model_info["optimized_reason"]
    )

    manual_values = [run["overhead_pct"] for run in manual_runs]
    optimized_values = [run["overhead_pct"] for run in optimized_runs]
    manual_mean = statistics.fmean(manual_values)
    optimized_mean = statistics.fmean(optimized_values)
    relative_reduction = (manual_mean - optimized_mean) / manual_mean * 100

    section(f"{model_info['name']} 三次实测占比汇总")
    print("人工基准三次占比：" + "、".join(f"{value:.3f}%" for value in manual_values))
    print("优化策略三次占比：" + "、".join(f"{value:.3f}%" for value in optimized_values))
    print(f"人工基准三次平均值：{manual_mean:.3f}%")
    print(f"优化策略三次平均值：{optimized_mean:.3f}%")
    print(f"优化后通信占比相对降低：{relative_reduction:.3f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root(), help="910c_two_experiments_v4 目录")
    args = parser.parse_args()
    root = args.root.resolve()

    banner("910C 不同模型的通信策略寻优结果")
    print(f"结果展示时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"结果数据根目录：{root / 'results' / 'comm'}")

    for model_info in MODELS:
        print_model(root, model_info)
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
