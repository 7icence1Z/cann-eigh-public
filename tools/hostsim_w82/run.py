#!/usr/bin/env python3
"""
W29-HOSTSIM：eigh kernel 的主机侧对拍工具

把任意变体的 linalg_eigh.cpp 用 g++ 在 PC 上编译运行，与 scipy.linalg.eigh
对拍，输出一张和平台同构的记分表。用途：

  * 正确性（pr）本地免费可测，不必上云
  * 任意 n（64 / 200 / 256）都能测，不受 UB/批次限制
  * 变体之间秒级对比，单变量实验不再消耗提交配额

用法：
  python run.py --variant <变体目录> --n 64 --batch 1 --uplo 0
  python run.py --variant <变体目录> --suite          # 12 个 case 全跑
  python run.py --variant A --variant B --suite       # 多变体并排对比

指标说明（平台只回传一个 pr，我们这里拆成三个，便于定位）：
  pr_raw   —— 直接逐元素 isclose（不减符号）
  pr_sign  —— 每列先按 dot<0 翻转符号再算（真实数值精度）
  lam_err  —— 特征值最大相对误差
平台要求 pr==1.0（rtol=atol=5e-3）且 12/12 全 Pass 才计分。
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHIM_DIR = HERE
GXX = r"C:\mingw64\bin\g++.exe"
RTOL = ATOL = 5e-3

# 平台 12 个 case 的形状（见 eigh/CHANGELOG.md 反推出的形状表）
# 奇数号 uplo=0('L')，偶数号 uplo=1('U') —— 成对出现，pr 略有差异，与此吻合
CASES = [
    (1, 16, 1, 0), (2, 64, 1, 1), (3, 256, 4, 0), (4, 15, 1, 0),
    (5, 50, 3, 0), (6, 200, 2, 1), (7, 16, 1, 1), (8, 64, 1, 0),
    (9, 256, 4, 1), (10, 15, 1, 1), (11, 50, 3, 1), (12, 200, 2, 0),
]


LAST_EXE = None


def build_and_run(variant: Path, n: int, batch: int, uplo: int,
                  mode: int, seed: int, out: Path, blocks: int = 1) -> tuple[bool, str]:
    kernel = variant / "linalg_eigh.cpp"
    if not kernel.exists():
        return False, f"找不到 {kernel}"
    wrapper = SHIM_DIR / "_kernel_under_test.cpp"
    wrapper.write_text('#include "%s"\n' % kernel.as_posix(), encoding="utf-8")

    # exe 必须按「变体 + 所有参与编译的头文件」的签名命名。
    # 早期只用单一 hostsim.exe + mtime 判断，导致变体 A 的源码比变体 B 的 exe 旧时
    # 会静默复用 B 的二进制 —— 测出来的其实是别的变体（踩过一次，结论全错）。
    def _mt(p: Path) -> int:
        return p.stat().st_mtime_ns if p.exists() else 0

    sig_src = "|".join([
        str(kernel.resolve()), str(_mt(kernel)),
        str(_mt(variant / "linalg_eigh_tiling.h")),
        str(_mt(variant / "tiling_key_linalg_eigh.h")),
        str(_mt(SHIM_DIR / "kernel_operator.h")),
        str(_mt(SHIM_DIR / "host_main.cpp")),
        str(_mt(SHIM_DIR / "ascendc" / "host_api" / "tiling" / "template_argument.h")),
    ])
    sig = hashlib.md5(sig_src.encode("utf-8")).hexdigest()[:10]
    cache = SHIM_DIR / ".cache"
    cache.mkdir(exist_ok=True)
    exe = cache / f"hostsim_{sig}.exe"

    if not exe.exists():
        cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread",
               "-I", str(SHIM_DIR), "-I", str(variant),
               str(SHIM_DIR / "host_main.cpp"), "-o", str(exe), "-static"]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return False, "编译失败:\n" + (r.stderr or r.stdout)[:3000]

    global LAST_EXE
    LAST_EXE = exe
    r = subprocess.run([str(exe), str(n), str(batch), str(uplo),
                        str(mode), str(seed), str(out), str(blocks)],
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return False, "运行失败:\n" + (r.stderr or r.stdout)[:3000]
    return True, r.stderr


def load_out(path: Path):
    raw = path.read_bytes()
    n, batch = struct.unpack_from("<2i", raw, 0)
    off = 8
    nA = n * n * batch
    A = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n)
    off += 4 * nA
    W = np.frombuffer(raw, "<f4", n * batch, off).reshape(batch, n)
    off += 4 * n * batch
    V = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n)
    return n, batch, A.copy(), W.copy(), V.copy()


def score(A, W, V, n, batch):
    """与 scipy.linalg.eigh 对拍，返回 (pr_raw, pr_sign, lam_err, 细节)"""
    pr_raw_all, pr_sign_all, lam_all = [], [], []
    worst = None
    for b in range(batch):
        lam, U = np.linalg.eigh(A[b].astype(np.float64))
        w, Q = W[b].astype(np.float64), V[b].astype(np.float64)

        lam_err = float(np.max(np.abs(w - lam)) / (np.max(np.abs(lam)) + 1e-30))
        lam_all.append(lam_err)

        near_raw = np.isclose(Q, U, rtol=RTOL, atol=ATOL)
        pr_raw = float(near_raw.mean())

        # 逐列符号归一（特征向量符号本身无意义）
        Qs = Q.copy()
        for j in range(n):
            if float(np.dot(Qs[:, j], U[:, j])) < 0:
                Qs[:, j] = -Qs[:, j]
        near_sig = np.isclose(Qs, U, rtol=RTOL, atol=ATOL)
        pr_sign = float(near_sig.mean())

        pr_raw_all.append(pr_raw)
        pr_sign_all.append(pr_sign)
        bad_cols = [j for j in range(n) if not near_sig[:, j].all()]
        if worst is None or pr_sign < worst[0]:
            worst = (pr_sign, b, len(bad_cols), bad_cols[:8],
                     float(np.max(np.abs(Qs - U))))
    return (float(np.mean(pr_raw_all)), float(np.mean(pr_sign_all)),
            float(np.max(lam_all)), worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True,
                    help="变体目录（含 linalg_eigh.cpp），可重复指定做并排对比")
    ap.add_argument("--n", type=int)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--uplo", type=int, default=0)
    ap.add_argument("--mode", type=int, default=0, help="0一般随机 1聚集谱 2病态")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--suite", action="store_true", help="跑平台 12 个 case 的形状")
    ap.add_argument("--skip", default="", help="suite 模式下跳过的 case 号，逗号分隔")
    args = ap.parse_args()

    variants = [(Path(v).name, Path(v)) for v in args.variant]
    if args.suite:
        todo = [c for c in CASES if str(c[0]) not in args.skip.split(",")]
    else:
        if args.n is None:
            ap.error("非 suite 模式需要 --n")
        todo = [(1, args.n, args.batch, args.uplo)]

    tmp = Path(tempfile.gettempdir()) / "hostsim_out.bin"
    for name, vdir in variants:
        print(f"\n{'='*100}\n变体: {name}   ({vdir})\n{'='*100}")
        hdr = f"{'tc':>3} {'n':>4} {'bt':>3} {'uplo':>4} | {'pr_raw':>7} {'pr_sign':>8} " \
              f"{'lam_err':>10} | 判定  最差 batch/坏列数"
        print(hdr)
        print("-" * len(hdr))
        npass = 0
        for tc, n, batch, uplo in todo:
            ok, msg = build_and_run(vdir, n, batch, uplo, args.mode, args.seed, tmp)
            if not ok:
                print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {'--':>7} {'--':>8} "
                      f"{'--':>10} | 运行失败")
                print("    " + msg.replace("\n", "\n    ")[:1200])
                continue
            n2, b2, A, W, V = load_out(tmp)
            pr_raw, pr_sign, lam_err, worst = score(A, W, V, n2, b2)
            passed = pr_sign >= 1.0 - 1e-12
            npass += int(passed)
            wtag = f"b{worst[1]}/{worst[2]}列" if worst else "-"
            print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {pr_raw:>7.4f} {pr_sign:>8.5f} "
                  f"{lam_err:>10.2e} | {'PASS' if passed else 'FAIL':<5} {wtag}")
        print("-" * len(hdr))
        print(f"合计: {npass}/{len(todo)} PASS")


if __name__ == "__main__":
    main()
