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
  lam_err  —— max(|Δλ|/(1+|λ_ref|))，≤1e-4 等价于逐元素混合容差
平台要求 pr==1.0（rtol=atol=5e-3）且 12/12 全 Pass 才计分。
"""
import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHIM_DIR = HERE


def _find_gxx() -> str:
    """按 CXX 环境变量 → PATH 上的 g++ → 本机 MinGW 安装位置 的顺序解析编译器。"""
    env = os.environ.get("CXX")
    if env:
        return env
    found = shutil.which("g++")
    if found:
        return found
    return r"C:\mingw64\bin\g++.exe"


GXX = _find_gxx()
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
    if not kernel.exists() and (variant / "op_kernel" / "linalg_eigh.cpp").exists():
        # 提交包形态的变体目录（op_host/ + op_kernel/ 四件套）也直接支持
        kernel = variant / "op_kernel" / "linalg_eigh.cpp"
    if not kernel.exists():
        return False, f"找不到 {kernel}"

    # exe 必须按「变体 + 所有参与编译的头文件」的签名命名。
    # 早期只用单一 hostsim.exe + mtime 判断，导致变体 A 的源码比变体 B 的 exe 旧时
    # 会静默复用 B 的二进制 —— 测出来的其实是别的变体（踩过一次，结论全错）。
    def _mt(p: Path) -> int:
        return p.stat().st_mtime_ns if p.exists() else 0

    # [w522] 非 cube 变体（含 lib/matmul）必须关掉 kernel_operator.h 的 cube 垫片，
    #   否则 `using ::matmul::MatmulImpl;` 与本垫片重定义冲突。这个开关要计入 exe 签名，
    #   否则会复用同名缓存里的另一个二进制（早期踩过"测到别的变体"的坑）。
    try:
        _src_bytes = kernel.read_bytes()
    except OSError:
        _src_bytes = b""
    _src_txt = _src_bytes.decode("utf-8", errors="replace")
    _nocube = "lib/matmul" in _src_txt
    _mmintf = SHIM_DIR / "lib" / "matmul" / "matmul_intf.h"
    sig_src = "|".join([
        str(kernel.resolve()),
        # ★ 签名里必须有**源码内容**，不能只有 mtime：拷贝/解包会保留或乱改 mtime，
        #   内容才是变体的身份。加上这一项顺带作废了所有旧缓存（含已知被污染的那些）。
        hashlib.md5(_src_bytes).hexdigest(),
        str(_mt(kernel)), "nocube=%d" % int(_nocube),
        str(_mt(variant / "linalg_eigh_tiling.h")),
        str(_mt(variant / "tiling_key_linalg_eigh.h")),
        str(_mt(SHIM_DIR / "kernel_operator.h")),
        str(_mt(SHIM_DIR / "host_main.cpp")),
        str(_mt(SHIM_DIR / "ascendc" / "host_api" / "tiling" / "template_argument.h")),
        # [w540] cube 替身也要计入签名，否则改了 lib/matmul/matmul_intf.h
        #   （例如新增 HsCubeCalls 仪表）会静默复用旧二进制，测出来的不是当前源码。
        str(_mt(_mmintf)),
    ])
    sig = hashlib.md5(sig_src.encode("utf-8")).hexdigest()[:10]
    cache = SHIM_DIR / ".cache"
    cache.mkdir(exist_ok=True)
    exe = cache / f"hostsim_{sig}.exe"

    # ★★ 并发隔离（2026-11-01 23:20 修）。原来 wrapper 无条件写在共享的
    #   `SHIM_DIR/_kernel_under_test.cpp`，而 exe 签名里**不含 wrapper 的内容**。
    #   两个进程同时跑本工具时：A 写 wrapper(→A) → B 覆盖 wrapper(→B) → A 才去 g++,
    #   于是 **A 编译的是 B 的源码，二进制却落进 A 的缓存槽**，此后永久复用、不报任何错。
    #   （已被 qlrot 于 2026-11-01 23:04–23:08 抓到现行：tau=1e-5 的读数与基线逐位相同。）
    #   现在 wrapper 与 host_main.cpp 的副本都放进按 sig 分槽的 build 目录：
    #   host_main.cpp 用引号包含 `_kernel_under_test.cpp`，引号包含先查**包含者所在目录**,
    #   所以必然命中本次的 wrapper；`kernel_operator.h` 落空后照常走 `-I SHIM_DIR`。
    build = SHIM_DIR / ".build" / sig
    build.mkdir(parents=True, exist_ok=True)
    wrapper = build / "_kernel_under_test.cpp"
    wrapper.write_text('#include "%s"\n' % kernel.as_posix(), encoding="utf-8")
    host_main = build / "host_main.cpp"
    shutil.copyfile(SHIM_DIR / "host_main.cpp", host_main)

    if not exe.exists():
        cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DEIGH_SEGPROF"]
        if _nocube:
            cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
        cmd += ["-I", str(SHIM_DIR), "-I", str(variant),
                str(host_main), "-o", str(exe), "-static"]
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
    """与 scipy.linalg.eigh 对拍。

    返回 (pr_raw, pr_sign, lam_err, orth, recon, fin, worst)：
      pr_raw  —— 逐元素 isclose（不翻符号）
      pr_sign —— 每列按 dot<0 翻符号后 isclose（**仅反映数值精度**，不能当 PASS 依据）
      lam_err —— max(|Δλ|/(1+|λ_ref|))（题面逐元素判据 ≤1e-4）
      orth    —— ‖QᵀQ−I‖_F（题面判据 ≤1e-4）
      recon   —— ‖A_eff−QΛQᵀ‖_F/‖A_eff‖_F（题面判据 ≤1e-4）
      fin     —— 输出是否全部有限（NaN/Inf 一律硬失败；以前 NaN 比较返回 False，
                 会被算成"零错误"，这是 w232 那批假绿的来源）
    """
    pr_raw_all, pr_sign_all, lam_all = [], [], []
    orth_all, recon_all = [], []
    fin = True
    worst = None
    for b in range(batch):
        lam, U = np.linalg.eigh(A[b].astype(np.float64))
        w, Q = W[b].astype(np.float64), V[b].astype(np.float64)
        if not (np.isfinite(w).all() and np.isfinite(Q).all()):
            fin = False
            pr_raw_all.append(0.0)
            pr_sign_all.append(0.0)
            lam_all.append(float("nan"))
            orth_all.append(float("nan"))
            recon_all.append(float("nan"))
            if worst is None:
                worst = (0.0, b, n, [], float("nan"))
            continue

        lam_err = float(np.max(np.abs(w - lam) / (1.0 + np.abs(lam))))
        lam_all.append(lam_err)

        # 题面两条矩阵判据（用实际输入 A_eff = tril+trilᵀ，与内核读法一致）
        Aef = np.tril(A[b].astype(np.float64)) + np.tril(A[b].astype(np.float64), -1).T
        orth_all.append(float(np.linalg.norm(Q.T @ Q - np.eye(n))))
        recon_all.append(float(np.linalg.norm(Aef - Q @ np.diag(w) @ Q.T)
                               / max(np.linalg.norm(Aef), 1e-300)))

        near_raw = np.isclose(Q, U, rtol=RTOL, atol=ATOL)
        pr_raw = float(near_raw.mean())

        # 逐列符号归一（特征向量符号本身无意义，仅用于"看数值精度"）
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
            float(np.nanmax(lam_all) if lam_all else float("nan")),
            float(np.nanmax(orth_all) if orth_all else float("nan")),
            float(np.nanmax(recon_all) if recon_all else float("nan")),
            fin, worst)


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
    ap.add_argument("--blocks", type=int, default=1,
                    help="模拟的 AIV 核数（>1 时 host_main 用多线程 + 真 pthread 屏障跑，"
                         "对应真机 GetBlockNum()）")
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
              f"{'lam_err':>10} {'orth':>9} {'recon':>9} {'fin':>3} | 判定  最差 batch/坏列数"
        print(hdr)
        print("-" * len(hdr))
        npass = 0        # 题面判据（有限性 + λ + 正交 + 重构）
        npass_plat = 0   # 平台代理（逐元素带符号 pr_raw ≥ 1，rtol=atol=5e-3）
        for tc, n, batch, uplo in todo:
            ok, msg = build_and_run(vdir, n, batch, uplo, args.mode, args.seed, tmp, args.blocks)
            if not ok:
                print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {'--':>7} {'--':>8} "
                      f"{'--':>10} {'--':>9} {'--':>9} {'--':>3} | 运行失败")
                print("    " + msg.replace("\n", "\n    ")[:1200])
                continue
            n2, b2, A, W, V = load_out(tmp)
            pr_raw, pr_sign, lam_err, orth, recon, fin, worst = score(A, W, V, n2, b2)
            # [w234-gate] 两类判定**分开**报，别混：
            #   * 题面判据（题面第 30-40 行）：有限 + λ≤1e-4 + 正交≤1e-4 + 重构≤1e-4
            #   * 平台代理：逐元素**带符号** pr_raw（平台实测不归一化列符号，W223/w232）
            #   以前只看 pr_sign（翻符号后的数值精度）⇒ 非有限输出、λ 超差都能"绿"。
            why = []
            if not fin:
                why.append('非有限')
            if not (lam_err <= 1e-4):
                why.append('λ')
            if not (orth <= 1e-4):
                why.append('正交')
            if not (recon <= 1e-4):
                why.append('重构')
            passed = not why
            plat = (fin and lam_err <= 1e-4 and pr_raw >= 1.0 - 1e-12)
            npass += int(passed)
            npass_plat += int(plat)
            wtag = f"b{worst[1]}/{worst[2]}列" if worst else "-"
            if why:
                wtag += ' 题面[' + ','.join(why) + ']'
            if not plat:
                wtag += ' 平台[*]'
            print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {pr_raw:>7.4f} {pr_sign:>8.5f} "
                  f"{lam_err:>10.2e} {orth:>9.2e} {recon:>9.2e} "
                  f"{'yes' if fin else 'NO':>3} | {'PASS' if passed else 'FAIL':<5} {wtag}")
        print("-" * len(hdr))
        print(f"合计: 题面判据 {npass}/{len(todo)} PASS ；平台代理(逐元素带符号) {npass_plat}/{len(todo)} PASS")


if __name__ == "__main__":
    main()
