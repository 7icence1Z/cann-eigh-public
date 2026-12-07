#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""res_gate.py — 资源闸门（启动任何 Mode3 实例前必过）

实测基线（2026-10-17，本机 WSL）：
  RAM total 9GB / available 7GB / swap 3GB   ← eigh 时代 10GB 墙的同一台机器
  /mnt/c 仅剩 9.7GB（95% 满）且是 9p ⇒ 工程产物一律落 /home（ext4，644GB 可用）
  nvidia-smi: GPU access blocked by the operating system ⇒ 本机不跑本地大模型；
    40-60 并发只能走回环桥/官方直连（不占显存）

2026-10-18 事故后加严（20 并行把宿主 D: 盘写满 → WSL 实例创建恒 E_FAIL）：
  1) 客机 `df /` 的"可用 623GB"是 **VHDX 虚拟容量**，不是真实上限；真上限是
     **承载 ext4.vhdx 的宿主卷**剩余空间（本机 /mnt/d，重放当时仅 ~13GB）。
  2) 因此闸门在原有"客机 ext4 剩余"之外，新增**宿主卷剩余**检查，并按磁盘
     反推"还能再开几个实例"（capacity_by_disk）。
  3) 主要放大器是调试转储（npuchk 单文件实测 14GB）。它的封顶由
     dispatch_m3.sh（ulimit -f + trap XFSZ）和 build_and_run_lstsq.sh 负责；
     本闸门只按"每实例磁盘预算"做准入控制。

判据（全部满足才放行）：
  available >= min_ram_gb（未显式指定时按实例数缩放 4.5 + 0.2×(n-6)）
  客机目标盘 free >= min_disk_gb（默认 5GB）
  宿主卷 free >= host_min_free_gb（默认 6GB，承载 VHDX 的真实卷）
  无 STOP 文件
  当前实例数 < max_instances，且 当前实例数 < capacity_by_disk

两种模式：
  （默认）单实例准入：n_inst = 当前 state/pids/*.pid 存活数
  --require-slots N ：波次启动前预检，要求"再开 N 个也放得下"

退出码：0 可启动 / 5 资源不足 / 6 已 STOP
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 默认值（全部可由环境变量覆盖；config/verimode3.env 记录当前决策）
DEFAULT_MIN_RAM_BASE_GB = 4.5     # 6 实例峰值的经验门槛
DEFAULT_MIN_RAM_STEP_GB = 0.2     # 每多一个实例追加
DEFAULT_MIN_DISK_GB = 5.0         # 客机 ext4
DEFAULT_HOST_MIN_FREE_GB = 6.0    # 宿主卷保留（OS + VHDX 元数据 + 余量）
DEFAULT_PER_INSTANCE_DISK_GB = 0.5  # 每实例磁盘预算（npuchk 封顶 512MB 后实测足够）
DEFAULT_HOST_VOLUME = "/mnt/d"    # 承载 ext4.vhdx 的宿主卷在客机内的挂载点


def env_f(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def env_s(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v else default


def meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = int(v.strip().split()[0]) // 1024  # MB
    return out


def running_instances() -> int:
    """存活实例数。

    2026-10-18: 仅靠 os.kill(pid,0) 会把"崩溃遗留的 pid 文件 + PID 被复用"算成
    在跑（假阳性 → 闸门误判已满 → 新实例全被拒）。因此再用 /proc/<pid>/cmdline
    校验身份，与 tri-agent-watchdog.sh 的做法一致。
    """
    n = 0
    for p in (ROOT / "state" / "pids").glob("*.pid"):
        try:
            pid = int(p.read_text().strip())
            os.kill(pid, 0)
        except Exception:
            continue
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ")
        except OSError:
            continue
        if b"dispatch_m3.sh" in cmd:
            n += 1
    return n


def disk_free_gb(path: str) -> float | None:
    """返回 path 所在文件系统的可用 GB；路径不可用返回 None（fail closed）。"""
    try:
        return shutil.disk_usage(path).free / (1024 ** 3)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ram-gb", type=float, default=None,
                    help="默认按实例数缩放 4.5 + 0.2×(n-6)")
    ap.add_argument("--min-disk-gb", type=float, default=DEFAULT_MIN_DISK_GB,
                    help="客机 ext4 剩余下限（默认 5GB）")
    ap.add_argument("--host-volume", default=env_s("VM3_HOST_VOLUME", DEFAULT_HOST_VOLUME),
                    help="承载 ext4.vhdx 的宿主卷在客机内的挂载点（默认 /mnt/d）")
    ap.add_argument("--host-min-free-gb", type=float,
                    default=env_f("VM3_HOST_MIN_FREE_GB", DEFAULT_HOST_MIN_FREE_GB),
                    help="宿主卷需保留的剩余空间（默认 6GB）")
    ap.add_argument("--per-instance-disk-gb", type=float,
                    default=env_f("VM3_PER_INSTANCE_DISK_GB", DEFAULT_PER_INSTANCE_DISK_GB),
                    help="每个实例的磁盘预算（默认 0.5GB）")
    ap.add_argument("--max-instances", type=int,
                    default=int(os.environ.get("VM3_MAX_INSTANCES", "10")))
    ap.add_argument("--require-slots", type=int, default=0,
                    help="波次预检：要求再开 N 个实例也放得下")
    ap.add_argument("--path", default=str(ROOT))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    want_slots = max(0, a.require_slots)
    n_inst = running_instances()
    # 2026-10-18 修正：波次预检问的是"容量够不够 N 个并发"，不是"在现有占用上
    # 还能不能再加 N 个"。批次在上一批收尾后才启动，若把上一批残留的 pid（实测
    # L-09 刚收尾时残留 1 个）计入，就会算出 1+10=11 > 10 而把整批误拒。
    # "现在的占用"由 dispatch 的单实例闸门（n_inst >= cap）负责，不在这里重复。
    target = want_slots if want_slots else n_inst

    if a.min_ram_gb is None:  # 2026-10-18: 门槛随实例数抬升（防过度放行→OOM）
        a.min_ram_gb = DEFAULT_MIN_RAM_BASE_GB + DEFAULT_MIN_RAM_STEP_GB * max(0, target - 6)

    m = meminfo()
    avail_gb = m.get("MemAvailable", 0) / 1024
    free_gb = disk_free_gb(a.path)
    host_free_gb = disk_free_gb(a.host_volume)
    stop = (ROOT / "STOP").exists()

    # 磁盘反推：宿主卷扣除保留后还能跑几个
    if host_free_gb is None or a.per_instance_disk_gb <= 0:
        capacity_by_disk = 0
    else:
        capacity_by_disk = int(max(0.0, host_free_gb - a.host_min_free_gb)
                               // a.per_instance_disk_gb)

    reasons = []
    if avail_gb < a.min_ram_gb:
        reasons.append(f"RAM available {avail_gb:.1f}GB < {a.min_ram_gb:.1f}GB")
    if free_gb is None:
        reasons.append(f"客机目标盘 {a.path} 不可读")
    elif free_gb < a.min_disk_gb:
        reasons.append(f"客机 disk free {free_gb:.1f}GB < {a.min_disk_gb}GB")
    if host_free_gb is None:
        reasons.append(f"宿主卷 {a.host_volume} 不可读（无法确认 VHDX 真实余量）")
    else:
        if host_free_gb < a.host_min_free_gb:
            reasons.append(
                f"宿主卷 {a.host_volume} free {host_free_gb:.1f}GB < 保留 {a.host_min_free_gb}GB")
        if capacity_by_disk <= 0:
            reasons.append(f"宿主卷余量不足一个实例（capacity_by_disk=0）")

    # 实例数上限：取"配置上限"与"磁盘反推上限"的较小者
    effective_cap = min(a.max_instances, capacity_by_disk) if capacity_by_disk else a.max_instances
    if want_slots:
        if want_slots > effective_cap:
            reasons.append(
                f"申请 {want_slots} 个并发 > 上限 {effective_cap}"
                f"（配置 {a.max_instances} / 磁盘反推 {capacity_by_disk}）；当前在跑 {n_inst}")
    else:
        if n_inst >= effective_cap:
            reasons.append(
                f"instances {n_inst} >= 上限 {effective_cap}"
                f"（配置 {a.max_instances} / 磁盘反推 {capacity_by_disk}）")
    if stop:
        reasons.append("STOP 文件存在")

    out = {
        "ok": not reasons,
        "ram_available_gb": round(avail_gb, 1),
        "ram_total_gb": round(m.get("MemTotal", 0) / 1024, 1),
        "swap_used_gb": round((m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1024, 1),
        "disk_free_gb": None if free_gb is None else round(free_gb, 1),
        "host_volume": a.host_volume,
        "host_free_gb": None if host_free_gb is None else round(host_free_gb, 1),
        "host_min_free_gb": a.host_min_free_gb,
        "per_instance_disk_gb": a.per_instance_disk_gb,
        "capacity_by_disk": capacity_by_disk,
        "instances": n_inst,
        "required_slots": want_slots,
        "max_instances": a.max_instances,
        "max_instances_effective": effective_cap,
        "gpu": "blocked-by-os",
        "reasons": reasons,
    }
    print(json.dumps(out, ensure_ascii=False) if a.json else
          ("OK " if out["ok"] else "DENY ") + json.dumps(out, ensure_ascii=False))
    if stop:
        return 6
    return 0 if out["ok"] else 5


if __name__ == "__main__":
    sys.exit(main())
