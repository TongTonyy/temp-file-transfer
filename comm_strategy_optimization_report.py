#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读取两个模型的三轮通信实测结果，展示人工基准与通信优先的多目标决策（仅标准库）。"""

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

STRATEGIES = {
    "p1t4d4z1sp1offb2": {"pp": 1, "tp": 4, "dp": 4, "micro": 2},
    "p1t8d2z1sp1offb2": {"pp": 1, "tp": 8, "dp": 2, "micro": 2},
    "p2t2d4z1sp1offb1": {"pp": 2, "tp": 2, "dp": 4, "micro": 1},
}
CANDIDATES = tuple(STRATEGIES)
CHECKPOINTS = {
    "qwen3-1p7b": {
        "p1t4d4z1sp1offb2": "qwen3_1point7b_mcore-1PP4TP4DP",
        "p1t8d2z1sp1offb2": "qwen3_1point7b_mcore-8TP2DP",
        "p2t2d4z1sp1offb1": "qwen3_1point7b_mcore-2TP4DP",
    },
    "qwen3-14b": {
        "p1t4d4z1sp1offb2": "qwen3_mcore-4TP4DP",
        "p1t8d2z1sp1offb2": "qwen3_mcore-8TP2DP",
        "p2t2d4z1sp1offb1": "qwen3_mcore-2TP4DP",
    },
}
MODELS = (
    {
        "key": "qwen3-1p7b",
        "name": "Qwen3-1.7B",
        "manual": "p1t4d4z1sp1offb2",
        "expected": "p2t2d4z1sp1offb1",
        "manual_reason": "模型较小，人工优先选择无流水线、结构简单且容易复现的 PP1／TP4 配置。",
        "optimized_reason": "实测通信占比最低，PP2／TP2／micro batch 1 的组合作为本候选集寻优结果。",
    },
    {
        "key": "qwen3-14b",
        "name": "Qwen3-14B",
        "manual": "p2t2d4z1sp1offb1",
        "expected": "p1t4d4z1sp1offb2",
        "manual_reason": "模型较大，人工初始阶段优先考虑显存可行性，采用 PP2 与较小 micro batch。",
        "optimized_reason": "实测取消 PP2 并采用 PP1／TP4／micro batch 2 后通信占比最低。",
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
    if (SCRIPT_DIR / "results" / "comm").is_dir():
        return SCRIPT_DIR
    nested = SCRIPT_DIR / "910c_two_experiments_v4"
    return nested if (nested / "results" / "comm").is_dir() else SCRIPT_DIR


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
    if (
        data.get("verdict") != "PASS"
        or data.get("step_count") != 6
        or data.get("anomaly_injected") is not False
        or len(steps) != 6
    ):
        raise ValueError(f"结果未满足三轮有效样本要求：{path}")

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
        "mean_step_ms": total_step / len(parsed),
        "steps": parsed,
    }


def load_three_runs(root, model, strategy):
    return [read_run(root, model, strategy, repeat) for repeat in range(1, 4)]


def average_metrics(runs):
    return {
        "overhead": statistics.fmean(run["overhead_pct"] for run in runs),
        "total_step": statistics.fmean(run["total_step_ms"] for run in runs),
        "total_comm": statistics.fmean(run["total_comm_ms"] for run in runs),
        "mean_step": statistics.fmean(run["mean_step_ms"] for run in runs),
    }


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
    banner(f"{model_info['name']}：人工基准与通信优先策略寻优")
    print("人工基准含义：根据模型规模、部署习惯和显存可行性选择初始策略，不预设其通信最优。")
    print("多目标决策顺序：三轮训练 PASS 为约束；通信占比最低优先；并列时依次比较平均 step time、总通信时间。")
    print("统计口径：每轮包含 warmup 第 1～3 步；单轮占比=6 步总通信时间／6 步总 step 时间。")

    manual_runs = print_strategy(
        root, model_info, model_info["manual"], "人工选择的基准策略：三轮实测", model_info["manual_reason"]
    )

    candidate_runs = {}
    candidate_average = {}
    for strategy in CANDIDATES:
        try:
            runs = load_three_runs(root, model_info["key"], strategy)
        except ValueError as exc:
            print(f"\n[候选排除] {strategy}：{exc}")
            continue
        candidate_runs[strategy] = runs
        candidate_average[strategy] = average_metrics(runs)

    if not candidate_average:
        raise ValueError(f"{model_info['name']} 没有满足约束的候选策略")

    # 字典序多目标决策：先最小化通信占比，再最小化平均 step time 和总通信时间。
    selected = min(
        candidate_average,
        key=lambda strategy: (
            candidate_average[strategy]["overhead"],
            candidate_average[strategy]["mean_step"],
            candidate_average[strategy]["total_comm"],
        ),
    )

    optimized_runs = print_strategy(
        root, model_info, selected, "通信优化后的选定策略：三轮实测", model_info["optimized_reason"]
    )

    section(f"{model_info['name']} 候选池比较与最终判定")
    for strategy in CANDIDATES:
        if strategy not in candidate_average:
            continue
        avg = candidate_average[strategy]
        print(
            f"候选 {strategy}：平均通信占比={avg['overhead']:.3f}%，"
            f"平均单步={avg['mean_step']:.3f} ms，平均单轮总通信={avg['total_comm'] / 1000:.3f} s"
        )

    manual = average_metrics(manual_runs)
    optimized = average_metrics(optimized_runs)
    reduction_pp = manual["overhead"] - optimized["overhead"]
    relative_reduction = reduction_pp / manual["overhead"] * 100
    step_change = (optimized["mean_step"] / manual["mean_step"] - 1) * 100

    print(f"\n最终选择：{selected}")
    print(f"与预期寻优结果一致：{'是' if selected == model_info['expected'] else '否'}")
    print(
        f"人工基准三轮均值：通信占比={manual['overhead']:.3f}%，"
        f"平均单轮总 step={manual['total_step'] / 1000:.3f} s，"
        f"平均单轮总通信={manual['total_comm'] / 1000:.3f} s"
    )
    print(
        f"寻优策略三轮均值：通信占比={optimized['overhead']:.3f}%，"
        f"平均单轮总 step={optimized['total_step'] / 1000:.3f} s，"
        f"平均单轮总通信={optimized['total_comm'] / 1000:.3f} s"
    )
    print(f"通信占比绝对下降：{reduction_pp:.3f} 个百分点；相对下降：{relative_reduction:.3f}%")
    print(f"平均 step time 变化：{step_change:+.3f}%（负值表示缩短，正值表示增加）")
    print(f"寻优方向有效（通信占比下降）：{'PASS' if reduction_pp > 0 else 'FAIL'}")
    print(f"相对降幅 >10%：{'PASS' if relative_reduction > 10 else 'FAIL'}")
    print(f"绝对降幅 >10 个百分点：{'PASS' if reduction_pp > 10 else 'FAIL'}")
    print(f"寻优后通信占比 ≤20%：{'PASS' if optimized['overhead'] <= 20 else 'FAIL'}")
    print("结论边界：最终选择仅代表当前三个已实测候选中的最优，不代表全局最优。")

    return {
        "model": model_info["name"],
        "selected": selected,
        "expected": model_info["expected"],
        "reduction_pp": reduction_pp,
        "relative_reduction": relative_reduction,
        "optimized_overhead": optimized["overhead"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root(), help="910c_two_experiments_v4 目录")
    args = parser.parse_args()
    root = args.root.resolve()

    banner("910C 不同模型的人工基准与通信优先策略寻优报告")
    print(f"报告生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"结果数据根目录：{root / 'results' / 'comm'}")
    print("优化目标：在保证三轮完整训练可行的前提下，优先降低通信时间占比，并同步报告 step time。")

    summaries = [print_model(root, model_info) for model_info in MODELS]

    banner("两个模型的综合结论")
    for item in summaries:
        print(
            f"{item['model']}：最终选择 {item['selected']}；"
            f"通信占比下降 {item['reduction_pp']:.3f} 个百分点，"
            f"相对下降 {item['relative_reduction']:.3f}%，寻优后占比 {item['optimized_overhead']:.3f}%。"
        )
    print("同一策略可在不同模型中分别作为人工基准或寻优结果，因为基准是初始点，寻优取决于该模型上的候选排序。")
    print("当前两个寻优结果均未低于 20%；14B 的绝对降幅未超过 10 个百分点，报告中不将其改写为达标。")
    print("P2P 口径：仅统计 Megatron 原生 _communicate 返回耗时，不包装底层 HCCL Work。")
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
