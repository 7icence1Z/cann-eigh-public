#!/usr/bin/env python3
"""W571y-BLOCKDIM 施工图 · §6 hostsim 逐位对拍（bit-exact，不是 isclose）

它验的不是「数值对不对」，而是**一条更强的命题**：

    对 n <= 64 的同一个 kernel 源码，把启动核数从 blockDim=20 改成
    blockDim=min(batch,20)，W（特征值）与 V（特征向量）的 **uint32 位模式逐个相同**。

做法：kernel 源码**一个字都不改**（work\\w646\\pkgB1 只读引用），
blockDim 由真机 host 决定，而在 hostsim 里它就是一个命令行参数 `blocks`
（= 真机 `GetBlockNum()`，见 tools/hostsim/host_main.cpp 的多线程映射）。
⇒ 直接跑 `blocks=20`（改前）与 `blocks=min(batch,20)`（改后）两次，比输出字节。

判据（全部必须满足，否则 FAIL）：
  C1  W 区 uint32 位模式：逐位相同
  C2  V 区 uint32 位模式：逐位相同
  C3  整文件 md5 相同（A 回读区也相同 —— 更强的兜底）
  C4  两次跑的 syncall 计数都为 0（n <= 64 路径零屏障 ⇒ 降核不会破坏 SyncAll）

用法：
  python bd_bitexact.py            # 全矩阵（约 4~6 分钟）
  python bd_bitexact.py --quick    # 只跑四小格 + 三缺陷格
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHIM = Path(r"D:\cann2026\tools\hostsim")
PKG = Path(r"D:\cann2026\work\w646\pkgB1")          # ★ 只读引用
KERNEL = PKG / "op_kernel" / "linalg_eigh.cpp"
GXX = r"C:\mingw64\bin\g++.exe"
CORE_HALF = 20                                      # num_cores_aiv/2，num_cores_aiv=40
BUILD = HERE / "build"
EXE = BUILD / "hostsim_bd.exe"


def blk_old(n, batch):
    """改前 :141-142"""
    return 40 if (n > 64 and n <= 200) else CORE_HALF


def blk_new(n, batch):
    """改后（施工图 H1-H4）；与 op_host 里的代码逐条对应"""
    if n > 64 and n <= 200:
        return 40
    if 1 <= n <= 64:
        return min(max(batch, 1), CORE_HALF)
    return CORE_HALF


def ensure_exe():
    BUILD.mkdir(parents=True, exist_ok=True)
    wrapper = BUILD / "_kernel_under_test.cpp"
    wrapper.write_text('#include "%s"\n' % KERNEL.as_posix(), encoding="utf-8")
    hm = BUILD / "host_main.cpp"
    if not hm.exists():
        shutil.copyfile(SHIM / "host_main.cpp", hm)
    if EXE.exists() and EXE.stat().st_mtime > max(KERNEL.stat().st_mtime,
                                                  (SHIM / "kernel_operator.h").stat().st_mtime,
                                                  hm.stat().st_mtime):
        return
    # kernel :14 有 `#include "lib/matmul_intf.h"` ⇒ 必须关掉 kernel_operator.h 的 cube 垫片，
    #   否则 `using ::matmul::MatmulImpl;` 与垫片重定义冲突（与 tools/hostsim/run.py 同口径）。
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DHOSTSIM_NO_CUBE_STANDIN",
           "-I", str(SHIM), "-I", str(PKG),
           str(hm), "-o", str(EXE), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        sys.exit("编译失败:\n" + (r.stderr or r.stdout)[:4000])


def run(exe, n, batch, uplo, mode, seed, out, blocks, matfile=None):
    """返回 (ok, syncall计数, stderr)。blocks == 1 时 shim 不打印 mc sync 行
       （单线程没有屏障可言）⇒ syncall 记 0。"""
    env = dict(os.environ)
    if matfile:
        env["EIGH_MATRIX_FILE"] = str(matfile)
    r = subprocess.run([str(exe), str(n), str(batch), str(uplo), str(mode),
                        str(seed), str(out), str(blocks)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    err = r.stderr or r.stdout or ""
    if r.returncode != 0:
        return False, None, err
    sync = 0 if blocks == 1 else None
    for line in err.splitlines():
        if "syncall=" in line:
            sync = int(line.split("syncall=")[1].split()[0])
    return True, sync, err


def regions(path, n, batch):
    raw = path.read_bytes()
    off = 8
    nA = n * n * batch
    off += 4 * nA                       # A
    w = raw[off:off + 4 * n * batch]; off += 4 * n * batch
    v = raw[off:off + 4 * nA]
    return raw, w, v


def build_cluster_gap(n, seed, batch=1, gap=2.5e-4):
    """显式 gap=2.5e-4 聚簇族（判据窗口 g ∈ [2.5e-4, 6e-4] 的下沿）：
       D_k = k*gap，A = Q D Qᵀ（float32，对称化）。batch>1 时返回 batch 个不同矩阵
       （行主序连续排布，与 host_main mode=9 的读法一致）。"""
    out = []
    for b in range(batch):
        rs = np.random.RandomState((seed + 7919 * b) & 0x7FFFFFFF)
        M = rs.randn(n, n)
        Q, _ = np.linalg.qr(M)
        D = (np.arange(n, dtype=np.float64) * gap)
        A = (Q * D) @ Q.T
        A = 0.5 * (A + A.T)
        out.append(A.astype(np.float32))
    return np.stack(out) if batch > 1 else out[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    ensure_exe()

    if args.quick:
        cases = [(15, 1), (16, 1), (50, 3), (64, 4), (24, 1), (40, 1), (56, 1)]
        seeds = [12345, 7]
        modes = [0, 1]
    else:
        ns = [1, 2, 3, 8, 15, 16, 24, 40, 50, 56, 64]
        cases = []
        for n in ns:
            bs = [1] if n < 8 else [1, 3, 4]
            if n == 15:
                bs = [1, 3]
            if n == 50:
                bs = [3, 1]
            if n == 64:
                bs = [4, 1]
            for b in bs:
                cases.append((n, b))
        seeds = [12345, 1, 7]
        modes = [0, 1, 9]     # 0 随机族 / 1 聚簇族(mode1) / 9 外部矩阵 = gap 2.5e-4 族

    tmp = HERE / "tmp_out"
    tmp.mkdir(exist_ok=True)
    rows, fails = [], 0
    t0 = time.time()
    for (n, batch) in cases:
        for uplo in (0, 1):
            for mode in modes:
                for seed in seeds:
                    matfile = None
                    if mode == 9:
                        matfile = tmp / f"mat_{n}_{batch}_{seed}.f32"
                        if not matfile.exists():
                            A = build_cluster_gap(n, seed, batch)
                            A.tofile(matfile)
                    o0, o1 = tmp / "o_old.bin", tmp / "o_new.bin"
                    ok0, s0, e0 = run(EXE, n, batch, uplo, mode, seed, o0, blk_old(n, batch), matfile)
                    ok1, s1, e1 = run(EXE, n, batch, uplo, mode, seed, o1, blk_new(n, batch), matfile)
                    if not (ok0 and ok1):
                        rows.append(dict(n=n, batch=batch, uplo=uplo, mode=mode, seed=seed,
                                         verdict="RUNFAIL", detail=(e0 or e1)[:200]))
                        fails += 1
                        continue
                    r0, w0, v0 = regions(o0, n, batch)
                    r1, w1, v1 = regions(o1, n, batch)
                    c1 = (w0 == w1)
                    c2 = (v0 == v1)
                    c3 = (hashlib.md5(r0).hexdigest() == hashlib.md5(r1).hexdigest())
                    c4 = (s0 == 0 and s1 == 0)
                    ok = c1 and c2 and c3 and c4
                    if not ok:
                        fails += 1
                    rows.append(dict(n=n, batch=batch, uplo=uplo, mode=mode, seed=seed,
                                     oldblk=blk_old(n, batch), newblk=blk_new(n, batch),
                                     sync0=s0, sync1=s1,
                                     W_bits=c1, V_bits=c2, all_md5=c3, sync0ok=c4,
                                     verdict="IDENT" if ok else "DIFF",
                                     wmd5=hashlib.md5(w0).hexdigest()[:12]))

    (HERE / "bd_bitexact_result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = []
    lines.append(f"{'n':>4} {'bt':>3} {'uplo':>4} {'mode':>4} {'seed':>6} | "
                 f"{'old':>4} {'new':>4} {'sync':>4} {'sync':>4} | W位 V位 整档 屏障 | 判定")
    lines.append("-" * 96)
    for r in rows:
        if r["verdict"] == "RUNFAIL":
            lines.append(f"{r['n']:>4} {r['batch']:>3} {r['uplo']:>4} {r['mode']:>4} "
                         f"{r['seed']:>6} | {'--':>4} {'--':>4} {'--':>4} {'--':>4} | "
                         f"-- -- -- -- | RUNFAIL {r['detail']}")
            continue
        lines.append(f"{r['n']:>4} {r['batch']:>3} {r['uplo']:>4} {r['mode']:>4} {r['seed']:>6} | "
                     f"{r['oldblk']:>4} {r['newblk']:>4} {r['sync0']:>4} {r['sync1']:>4} | "
                     f"{'=' if r['W_bits'] else 'X':>2} {'=' if r['V_bits'] else 'X':>2} "
                     f"{'=' if r['all_md5'] else 'X':>3} {'=' if r['sync0ok'] else 'X':>4} | {r['verdict']}")
    lines.append("-" * 96)
    ncase = len(rows)
    lines.append(f"合计 {ncase} 条配置（每条 = 改前/改后各一次运行）× "
                 f"判据 C1..C4 => {'全部逐位相同' if fails == 0 else f'{fails} 条不一致'}；"
                 f"耗时 {time.time() - t0:.0f}s")
    out = "\n".join(lines)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(out)
    (HERE / "bd_bitexact_result.txt").write_text(out + "\n", encoding="utf-8")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
