#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-14B 三次重复训练：910C 运行环境与 step 耗时稳定性验收脚本。

依赖：仅 Python 标准库，无需安装 numpy、pandas、scipy。
默认数据目录：/root/20261221train/qwen3_14b/macro_repeats

用法：
    python qwen14b_stability_acceptance.py
    python qwen14b_stability_acceptance.py --print-all-steps
    python qwen14b_stability_acceptance.py --base-dir /path/to/macro_repeats
    python qwen14b_stability_acceptance.py --skip-system-info

统计口径：
    1. 读取每个 run 的全部原始 step；--print-all-steps 可逐行打印。
    2. 仅排除 iteration 1-5 的预热数据，不额外删除任何极值。
    3. 三个核心稳定性指标：CV、P5-P95、三次 run 平均耗时极差率。
"""

import argparse
import csv
import importlib.metadata
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_BASE_DIR = Path("/root/20261221train/qwen3_14b/macro_repeats")
WARMUP_STEPS = 5
EXPECTED_RUNS = ("run1", "run2", "run3")


def banner(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def section(title):
    print("\n" + "-" * 76)
    print(title)
    print("-" * 76)


def human_size(size):
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024


def local_time(timestamp):
    return datetime.fromtimestamp(timestamp).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def format_command(command):
    return " ".join(str(part) for part in command)


def run_read_only_command(title, command, line_limit=None, tail=False, timeout=20):
    """执行只读系统查询；单项失败不会影响后续验收统计。"""
    section(title)
    print(f"执行命令：{format_command(command)}")
    executable = shutil.which(str(command[0]))
    if executable is None:
        print(f"结果：命令不可用（{command[0]}），跳过本项。")
        return
    try:
        completed = subprocess.run(
            [str(part) for part in command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        output = completed.stdout or ""
        lines = output.splitlines()
        if line_limit is not None and len(lines) > line_limit:
            omitted = len(lines) - line_limit
            lines = lines[-line_limit:] if tail else lines[:line_limit]
            output = "\n".join(lines)
            output += f"\n……（为控制终端长度，省略 {omitted} 行）"
        print(output.rstrip() if output.strip() else "（命令无输出）")
        print(f"命令退出码：{completed.returncode}")
    except subprocess.TimeoutExpired:
        print(f"结果：命令超过 {timeout} 秒未完成，已跳过。")
    except PermissionError as exc:
        print(f"结果：权限不足：{exc}")
    except OSError as exc:
        print(f"结果：命令执行失败：{exc}")


def print_file_if_exists(title, path):
    section(title)
    file_path = Path(path)
    print(f"读取路径：{file_path}")
    if not file_path.is_file():
        print("结果：文件不存在或当前用户不可访问。")
        return
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        print(content.rstrip() if content.strip() else "（空文件）")
    except OSError as exc:
        print(f"读取失败：{exc}")


def collect_system_info():
    banner("第一部分：910C 软硬件、软件栈与部署运行历史")
    print(f"报告生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("说明：以下全部为只读查询；单项命令不可用不会中断实测数据统计。")

    commands = [
        ("主机与系统信息", ["hostnamectl"], 80, False),
        ("操作系统发行版", ["cat", "/etc/os-release"], 50, False),
        ("内核与系统架构", ["uname", "-a"], 10, False),
        ("本次开机时长", ["uptime", "-p"], 10, False),
        ("本次启动时间", ["who", "-b"], 10, False),
        ("历史启动记录（最多显示最近 20 条）", ["last", "reboot", "-F"], 20, False),
        ("journald 保存的启动历史（最多显示前 20 条）", ["journalctl", "--list-boots", "--no-pager"], 20, False),
        ("CPU 参数", ["lscpu"], 100, False),
        ("内存参数", ["free", "-h"], 20, False),
        ("块设备与挂载点", ["lsblk", "-o", "NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS"], 100, False),
        ("文件系统容量", ["df", "-hT"], 100, False),
        ("Ascend NPU 总览", ["npu-smi", "info"], 160, False),
        ("NPU 0 板卡信息", ["npu-smi", "info", "-t", "board", "-i", "0"], 100, False),
        ("NPU 0 健康状态", ["npu-smi", "info", "-t", "health", "-i", "0"], 100, False),
    ]
    for title, command, limit, tail in commands:
        run_read_only_command(title, command, line_limit=limit, tail=tail, timeout=30)

    print_file_if_exists("Ascend 驱动版本文件", "/usr/local/Ascend/driver/version.info")
    print_file_if_exists("CANN Toolkit version.cfg", "/usr/local/Ascend/ascend-toolkit/latest/version.cfg")
    print_file_if_exists("CANN Toolkit version.info", "/usr/local/Ascend/ascend-toolkit/latest/version.info")

    section("当前 Python 与关键软件包")
    print(f"Python 可执行文件：{sys.executable}")
    print(f"Python 版本：{sys.version.replace(chr(10), ' ')}")
    print(f"Python 平台：{platform.platform()}")
    for key in ("CONDA_DEFAULT_ENV", "CONDA_PREFIX", "ASCEND_HOME", "ASCEND_TOOLKIT_HOME"):
        print(f"环境变量 {key}：{os.environ.get(key, '未设置')}")
    for package in (
        "torch", "torch-npu", "numpy", "pandas", "scipy",
        "megatron-core", "mindspeed", "mindspeed-llm", "transformers",
    ):
        try:
            print(f"Python 包 {package}：{importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"Python 包 {package}：未通过 importlib.metadata 找到（不代表功能一定不可用）")
        except Exception as exc:
            print(f"Python 包 {package}：版本查询失败：{exc}")

    section("部署历史补充证据")
    print("说明：目录 Modify 时间会随目录内容变化，不等同于初始安装日期。")
    for path in (
        "/root/miniconda3/envs/llm_env",
        "/root/MindSpeed-LLM",
        "/root/20261221train/qwen3_14b",
    ):
        run_read_only_command(
            f"目录时间元数据：{path}",
            ["stat", "-c", "路径: %n\nBirth: %w\nModify: %y", path],
            line_limit=20,
        )
    run_read_only_command(
        "最早的 20 条 RPM 安装记录（仅作部署历史佐证）",
        ["rpm", "-qa", "--last"],
        line_limit=20,
        tail=True,
        timeout=30,
    )
    section("生产环境证据解释边界")
    print("uptime 仅表示本次连续开机时长，不等于服务器初始部署时长。")
    print("历史启动、软件安装和目录时间可作为部署历史佐证。")
    print("是否属于正式生产环境，仍应结合资产记录、CMDB、部署单或运维记录确认。")


def birth_time(path):
    stat_command = shutil.which("stat")
    if not stat_command:
        return "无法查询（stat 命令不可用）"
    try:
        result = subprocess.run(
            [stat_command, "-c", "%w", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=10,
            check=False,
        )
        value = result.stdout.strip()
        if result.returncode == 0 and value and value != "-":
            return value
        return "文件系统未提供或不支持 Birth 时间"
    except (OSError, subprocess.TimeoutExpired):
        return "查询失败"


def percentile(values, probability):
    """与常见线性插值分位数一致：position=(n-1)*p。"""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("无法对空数据计算分位数")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def read_run(base_dir, run_name, print_all_steps=False):
    path = (base_dir / run_name / "steps.csv").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {run_name} 实测文件：{path}")

    metadata = path.stat()
    records = []
    seen_iterations = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"iteration", "elapsed_ms"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} 缺少必要列：{sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                iteration = int(row["iteration"])
                elapsed_ms = float(row["elapsed_ms"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path} 第 {line_number} 行数据无效：{exc}") from exc
            if iteration in seen_iterations:
                raise ValueError(f"{path} 存在重复 iteration：{iteration}")
            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                raise ValueError(f"{path} 第 {line_number} 行 elapsed_ms 必须为有限正数")
            seen_iterations.add(iteration)
            records.append({
                "iteration": iteration,
                "elapsed_ms": elapsed_ms,
                "elapsed_s": elapsed_ms / 1000.0,
                "timestamp": (row.get("timestamp") or "").strip(),
            })

    records.sort(key=lambda item: item["iteration"])
    if not records:
        raise ValueError(f"{path} 不含任何 step 数据")

    valid = [item for item in records if item["iteration"] > WARMUP_STEPS]
    if not valid:
        raise ValueError(f"{path} 排除前 {WARMUP_STEPS} 个预热 step 后无有效数据")

    return {
        "run_name": run_name,
        "path": path,
        "size": metadata.st_size,
        "mtime": local_time(metadata.st_mtime),
        "birth": birth_time(path),
        "records": records,
        "valid": valid,
        "print_all_steps": print_all_steps,
    }


def cv(values):
    if len(values) < 2:
        return float("nan")
    mean = statistics.fmean(values)
    if mean == 0:
        return float("nan")
    return statistics.stdev(values) / mean * 100.0


def print_run(run):
    run_name = run["run_name"]
    records = run["records"]
    valid = run["valid"]
    values = [item["elapsed_s"] for item in valid]

    banner(f"第二次实测数据读取：{run_name}" if run_name == "run2" else
           f"第三次实测数据读取：{run_name}" if run_name == "run3" else
           f"第一次实测数据读取：{run_name}")
    print(f"读取文件路径：{run['path']}")
    print(f"文件大小：{run['size']:,} bytes（{human_size(run['size'])}）")
    print(f"文件修改时间：{run['mtime']}")
    print(f"文件创建时间（Birth）：{run['birth']}")
    print(f"CSV 首个 step 时间戳：{records[0]['timestamp'] or '未提供'}")
    print(f"CSV 最后 step 时间戳：{records[-1]['timestamp'] or '未提供'}")
    print(f"iteration 范围：{records[0]['iteration']}–{records[-1]['iteration']}")

    section(f"{run_name} 原始数据量与预热排除")
    print(f"原始 step 数：{len(records):,}")
    print(f"排除预热 step：iteration 1–{WARMUP_STEPS}，共 {WARMUP_STEPS} 个")
    print(f"纳入稳定性统计：{len(valid):,} 个 step")
    print("排除口径：仅排除预热，不额外删除任何高耗时或低耗时极值。")

    if run["print_all_steps"]:
        section(f"{run_name} 全部原始 step time（包含预热 step）")
        print("iteration,elapsed_ms,elapsed_s,warmup_excluded")
        for item in records:
            warmup = "True" if item["iteration"] <= WARMUP_STEPS else "False"
            print(f"{item['iteration']},{item['elapsed_ms']:.1f},{item['elapsed_s']:.4f},{warmup}")
    else:
        section(f"{run_name} 原始逐行打印状态")
        print("已读取全部原始 step，但默认不在终端逐行刷屏。")
        print("如需打印全部原始值，请增加参数：--print-all-steps")

    section(f"{run_name} 核心稳定性指标")
    print(f"平均 step 耗时（基础统计量）：{statistics.fmean(values):.6f} 秒")
    print(f"核心指标 1——CV（变异系数）：{cv(values):.4f}%")
    print(f"核心指标 2——P5～P95：{percentile(values, 0.05):.6f}～{percentile(values, 0.95):.6f} 秒")
    print("P5～P95 含义：中间 90% 的有效 step 位于该区间内。")


def print_summary(runs):
    banner("第三部分：三次 14B 实测数据量与稳定性汇总")
    section("数据量核算")
    raw_total = 0
    valid_total = 0
    all_values = []
    run_means = []

    for run in runs:
        raw_count = len(run["records"])
        valid_values = [item["elapsed_s"] for item in run["valid"]]
        raw_total += raw_count
        valid_total += len(valid_values)
        all_values.extend(valid_values)
        run_means.append(statistics.fmean(valid_values))
        print(
            f"{run['run_name']}：原始 {raw_count:,} step，"
            f"排除前 {WARMUP_STEPS} 个，统计 {len(valid_values):,} step"
        )

    warmup_total = raw_total - valid_total
    print(f"\n原始 step 总数：{raw_total:,}")
    print(f"排除预热 step 总数：{warmup_total}")
    print(f"最终纳入统计 step 总数：{valid_total:,}")
    print(f"计算关系：{raw_total:,} − {warmup_total} = {valid_total:,}")
    print("注意：每个 run 均独立排除前 5 个预热 step。")

    section("核心指标 1：CV（每个 run 及三次合并）")
    for run in runs:
        values = [item["elapsed_s"] for item in run["valid"]]
        print(f"{run['run_name']}：{cv(values):.4f}%")
    print(f"三次合并：{cv(all_values):.4f}%")
    print("解释：CV 越小，step 耗时整体离散程度越低；合并 CV 由全部有效值直接计算，不是三个 CV 的平均。")

    section("核心指标 2：P5～P95（每个 run 及三次合并）")
    for run in runs:
        values = [item["elapsed_s"] for item in run["valid"]]
        print(f"{run['run_name']}：{percentile(values, 0.05):.6f}～{percentile(values, 0.95):.6f} 秒")
    print(f"三次合并：{percentile(all_values, 0.05):.6f}～{percentile(all_values, 0.95):.6f} 秒")
    print("解释：该区间描述中间 90% 的有效 step，不依赖单个最大值或最小值。")

    section("核心指标 3：三次 run 平均耗时极差率")
    for run, mean_value in zip(runs, run_means):
        print(f"{run['run_name']} 平均 step 耗时：{mean_value:.6f} 秒")
    grand_mean = statistics.fmean(run_means)
    mean_range = max(run_means) - min(run_means)
    range_rate = mean_range / grand_mean * 100.0
    print(f"三次 run 均值的平均值：{grand_mean:.6f} 秒")
    print(f"三次 run 均值的最大差值：{mean_range:.6f} 秒")
    print(f"三次 run 平均耗时极差率：{range_rate:.4f}%")
    print("解释：极差率越小，三次完整 epoch 实验的整体重复性越好。")

    section("验收统计口径声明")
    print("本报告仅使用实测数据，不读取仿真数据，不计算 MAPE 或其他仿真误差。")
    print("稳定性统计仅排除每个 run 的前 5 个预热 step，不进行额外极值剔除。")
    print("CV、P5～P95、run 均值极差率分别描述整体波动、主要分布区间和跨 run 重复性。")


def parse_args():
    parser = argparse.ArgumentParser(
        description="读取 Qwen3-14B 三次实测 step 耗时并输出环境信息与三个核心稳定性指标。"
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR, help="包含 run1/run2/run3 的目录")
    parser.add_argument("--print-all-steps", action="store_true", help="逐行打印全部原始 step，包括预热 step")
    parser.add_argument("--skip-system-info", action="store_true", help="跳过软硬件查询，仅执行实测数据统计")
    return parser.parse_args()


def main():
    args = parse_args()
    print("Qwen3-14B 三次重复训练：实测 step 耗时稳定性验收")
    print(f"脚本版本：1.0（仅 Python 标准库）")
    print(f"数据根目录：{args.base_dir.resolve()}")
    print(f"预热排除规则：每个 run 的 iteration 1–{WARMUP_STEPS}")

    if not args.skip_system_info:
        collect_system_info()
    else:
        banner("第一部分已跳过：用户指定 --skip-system-info")

    banner("第二部分：读取 14B 模型三次实测原始数据")
    runs = [read_run(args.base_dir, run_name, args.print_all_steps) for run_name in EXPECTED_RUNS]
    for run in runs:
        print_run(run)
    print_summary(runs)
    banner("分析与输出完成")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, PermissionError) as exc:
        print(f"\n错误：{exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n用户中断执行。", file=sys.stderr)
        sys.exit(130)
