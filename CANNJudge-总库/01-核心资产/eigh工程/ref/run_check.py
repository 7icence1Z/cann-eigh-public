"""run_check.py -- eigh CPU 参考实现一键自检。

用法：
    python3 run_check.py            # 默认跳过 heavy 用例
    python3 run_check.py --full     # 全跑（含 n=512 用例，较慢）
    python3 run_check.py --tol 1e-6 # 覆盖内部收敛 tol（默认 1e-6）
    python3 run_check.py --f64      # 附加 float64 对照（精度余量验证）
    python3 run_check.py --tol-sweep 1e-3 1e-4 1e-5 1e-6 1e-7
                                    # 对代表性小用例做 tol 敏感性实验

判分口径（TASK-BRIEF §1.1）：
  - 特征值：逐元素 |Δλ| <= 1e-4 + 1e-4*|λ_golden|（golden=scipy.linalg.eigh float64）
  - 正交性：||Q^T Q - I||_F <= 1e-4
  - 重构：  ||A_eff - Q diag(λ) Q^T||_F <= 1e-4 * ||A_eff||_F
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jacobi_ref import (complete_symmetric, eigenvalue_error_vs_golden,  # noqa: E402
                        jacobi_eigh, orthogonality_error,
                        reconstruction_error)

CRIT = 1e-4  # 题面判分口径


def check_case(entry, tol, dtype=np.float32, use_reorth=True):
    d = np.load(HERE / "cases" / entry["file"], allow_pickle=False)
    A, uplo = d["A"], str(d["uplo"])
    A_eff = complete_symmetric(A, uplo)
    t0 = time.perf_counter()
    w, Q, info = jacobi_eigh(A, uplo=uplo, tol=tol, max_sweeps=100,
                             dtype=dtype, return_info=True, reorth=use_reorth)
    dt = time.perf_counter() - t0
    orth = float(np.max(orthogonality_error(Q)))
    recon = float(np.max(reconstruction_error(A_eff, w, Q)))
    eig_abs, eig_scaled = eigenvalue_error_vs_golden(A_eff, w)
    ok = (eig_scaled <= 1.0) and (orth <= CRIT) and (recon <= CRIT) and info["converged"]
    return dict(name=entry["name"], n=entry["n"], batch=entry["batch"],
                uplo=uplo, kind=entry["kind"], sweeps=info["sweeps"],
                eig_max_abs=eig_abs, eig_scaled=eig_scaled, orth=orth,
                recon=recon, time=dt, ok=bool(ok), converged=info["converged"],
                off_ratio=info["final_off_ratio_max"])


def fmt_row(r, dtype_tag=""):
    res = "PASS" if r["ok"] else "FAIL"
    return (f"{r['name']:<32} {r['n']:>4} {r['batch']:>5} {r['uplo']:>4} "
            f"{r['kind'][:5]:>5} {r['sweeps']:>6} {r['eig_max_abs']:>11.3e} "
            f"{r['orth']:>10.3e} {r['recon']:>10.3e} {r['time']:>8.2f}  {res}{dtype_tag}")


HEADER = (f"{'case':<32} {'n':>4} {'batc':>5} {'uplo':>4} {'kind':>5} {'swp':>6} "
          f"{'|dlam|max':>11} {'orth':>10} {'recon':>10} {'time_s':>8}  result")


def run(args):
    manifest = json.loads((HERE / "cases" / "manifest.json").read_text())
    cases = [e for e in manifest if args.full or not e["heavy"]]
    skipped = [e for e in manifest if e["heavy"] and not args.full]
    use_reorth = not args.no_reorth

    print(f"# eigh CPU 参考实现自检  (内部 tol={args.tol}, 主路径 dtype=float32, "
          f"判分口径 {CRIT:g})")
    print(f"# golden 对照: scipy.linalg.eigh(float64) ；heavy 用例: "
          f"{'全跑(--full)' if args.full else '默认跳过'}")
    print(f"# Q 重正交: {'NS-reorth(f64 内部, 每 sweep 1 步)' if use_reorth else '关闭(--no-reorth, 纯 fp32 累积)'}")
    print()
    print(HEADER)
    results = []
    for e in cases:
        r = check_case(e, args.tol, use_reorth=use_reorth)
        results.append(r)
        print(fmt_row(r), flush=True)
    for e in skipped:
        print(f"{e['name']:<32} {e['n']:>4} {e['batch']:>5} {e['uplo']:>4} "
              f"{e['kind'][:5]:>5} {'-':>6} {'-':>11} {'-':>10} {'-':>10} "
              f"{'-':>8}  SKIP(heavy, --full 开启)")
    n_pass = sum(r["ok"] for r in results)
    print(f"\n# 结果: {n_pass}/{len(results)} PASS"
          f"（heavy 跳过 {len(skipped)} 例）")

    if results:
        sweeps = [r["sweeps"] for r in results]
        sw = np.array(sweeps)
        t = np.array([r["time"] for r in results])
        print(f"# sweep 数统计: min={sw.min()} median={np.median(sw):.1f} "
              f"max={sw.max()}")
        print(f"# 耗时统计:    total={t.sum():.2f}s max={t.max():.2f}s")
        worst_eig = max(r["eig_scaled"] for r in results)
        worst_orth = max(r["orth"] for r in results)
        worst_rec = max(r["recon"] for r in results)
        print(f"# 最差指标: eig_scaled={worst_eig:.3e} (阈值 1)  "
              f"orth={worst_orth:.3e} (阈值 1e-4)  recon={worst_rec:.3e} (阈值 1e-4)")

    (HERE / "results.json").write_text(
        json.dumps(dict(tol=args.tol, full=args.full, results=results),
                   indent=2) + "\n")

    # ---- float64 内部累加对照（精度余量验证开关）----
    if args.f64:
        print("\n# ---- float64 内部累加对照（非 heavy 用例全集；f64 的 n512_b64\n# 单例需 ~40min 纯 CPU，对“误差源于 f32 表示”的结论无增量信息）----")
        print(HEADER)
        f64 = []
        for e in cases:
            if e["heavy"]:
                print(f"{e['name']:<32} {e['n']:>4} {e['batch']:>5} {e['uplo']:>4} "
                      f"{e['kind'][:5]:>5} {'-':>6} {'-':>11} {'-':>10} {'-':>10} "
                      f"{'-':>8}  SKIP(heavy, f64 对照无增量)  [f64]")
                continue
            r = check_case(e, args.tol, dtype=np.float64)
            f64.append(r)
            print(fmt_row(r, dtype_tag="  [f64]"), flush=True)
        if results and f64:
            r32 = max(r["eig_scaled"] for r in results)
            r64 = max(r["eig_scaled"] for r in f64)
            o32 = max(r["orth"] for r in results)
            o64 = max(r["orth"] for r in f64)
            print(f"# float32 vs float64 最差指标: eig_scaled {r32:.3e} vs "
                  f"{r64:.3e} | orth {o32:.3e} vs {o64:.3e}")

    # ---- tol 敏感性实验（float32 能否在给定内部 tol 下稳过 1e-4）----
    if args.tol_sweep:
        probe = [e for e in cases if e["n"] <= 100]
        print(f"\n# ---- 内部 tol 敏感性 (float32, 用例 n<=100 共 {len(probe)} 例) ----")
        print(f"{'tol':>8} {'max eig_scaled':>15} {'max orth':>11} "
              f"{'max recon':>11} {'max sweeps':>11}  结论")
        for tv in args.tol_sweep:
            rs = [check_case(e, tv) for e in probe]
            me = max(r["eig_scaled"] for r in rs)
            mo = max(r["orth"] for r in rs)
            mr = max(r["recon"] for r in rs)
            ms = max(r["sweeps"] for r in rs)
            ok = me <= 1.0 and mo <= CRIT and mr <= CRIT
            print(f"{tv:>8.0e} {me:>15.3e} {mo:>11.3e} {mr:>11.3e} "
                  f"{ms:>11}  {'PASS' if ok else 'FAIL'}")

    return 0 if n_pass == len(results) else 1


def main():
    ap = argparse.ArgumentParser(description="eigh CPU 参考实现自检")
    ap.add_argument("--full", action="store_true", help="包含 heavy 用例（n=512）")
    ap.add_argument("--tol", type=float, default=1e-6, help="内部收敛 tol")
    ap.add_argument("--f64", action="store_true", help="追加 float64 对照表")
    ap.add_argument("--no-reorth", action="store_true",
                    help="关闭 CholQR2 重正交（复现纯 fp32 累积的正交性漂移）")
    ap.add_argument("--tol-sweep", type=float, nargs="*", default=None,
                    metavar="TOL", help="对小用例做内部 tol 敏感性实验")
    args = ap.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
