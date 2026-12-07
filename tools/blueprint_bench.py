#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""blueprint_bench.py — 平台判分口径的本地对拍台（零提交额度）

干什么
  把"某个 Python 蓝本实现"和"平台同款真值（numpy.linalg.eigh = dsyevd）"放在一起，
  按**平台的 pr 口径**打分：逐元素 isclose(rtol=atol=5e-3) 的匹配率，
  失配率 error_ratio = 1 - pr，门槛 1e-4（即 ≥99.99% 元素匹配才算过）。

为什么这么算
  平台只回 {pr, time}，pr 是逐元素匹配率且**不做逐列反号对齐**（见 CHANGELOG 第十六轮）。
  所以本地也必须用同一个口径算，否则"本地全绿、平台 0"这种事故会重演。
  同时额外给一列 pr_aligned（把每列整体反号后再比），用来区分：
    pr 低 + pr_aligned 高 ⇒ 纯符号/排序约定问题（好修）
    pr 低 + pr_aligned 也低 ⇒ 真数值问题（难修）

用法
  # 默认：chain_fix 蓝本，平台 6 档 n 中的小档
  python tools/blueprint_bench.py

  # 指定实现 / 形状 / 随机种子 / 精度截断位
  python tools/blueprint_bench.py --impl <path.py> --n 8,15,16,24,32,50 --seeds 3 --bits 53

  # 复现"EPS 才是符号翻转杠杆"那一类扫描（平台/本地争议时最有用）
  python tools/blueprint_bench.py --sweep 2.2e-16,1e-8,1e-6,1e-5,1e-3 --n 15,16,50

  # 病态矩阵
  python tools/blueprint_bench.py --cond 1e3 --n 50 --seeds 2

  # 落 json，便于写进探索树 facts
  python tools/blueprint_bench.py --json bench.json

注意
  * chain_fix.py 把 EPS 写死在 dsteqr 内部（`EPS = np.finfo(float64).eps/2`），
    本工具在**内存里**打补丁（不改原文件），--sweep 靠的就是这个。
  * 纯 Python 实现很慢：n=50 ≈ 1–3 s/例，n>64 慎用。
  * 未收录 dstedc_lapack.py（归档缺失），若你恢复了该文件，用 --impl 指过去即可。
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMPL = ROOT / "CANNJudge-总库/01-核心资产/eigh工程/work/householder/claude-round-1-20261012/chain_fix.py"
RTOL = ATOL = 5e-3          # 平台容差（与 kernel 内 isclose 口径一致）
PASS_ERR = 1e-4             # 平台 Pass 门槛：失配率 ≤ 1e-4


# ------------------------------------------------------------------ 载入蓝本
def load_impl(path: Path, eps=None):
    """exec 蓝本源码到独立模块；eps 给定时在内存里把 EPS 改成常量。"""
    src = path.read_text(encoding="utf-8", errors="replace")
    patched = False
    if eps is not None:
        pat = "EPS = np.finfo(np.float64).eps / 2.0"
        if pat in src:
            src = src.replace(pat, "EPS = float(__EPS_OVERRIDE__)")
            patched = True
        else:
            # 退化处理：把任何 `EPS = np.finfo(...)...eps` 形式替换掉
            import re as _re
            new, k = _re.subn(r"EPS\s*=\s*np\.finfo\([^)]*\)\.eps[^\n]*",
                              "EPS = float(__EPS_OVERRIDE__)", src)
            if k:
                src, patched = new, True
    mod = types.ModuleType("impl_under_test")
    mod.__dict__["__EPS_OVERRIDE__"] = float(eps) if eps is not None else None
    mod.__dict__["__file__"] = str(path)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod, patched


def get_solver(mod, fname):
    fn = getattr(mod, fname, None)
    if fn is None:
        raise SystemExit("!! %s 里没有 %s()" % (mod.__file__, fname))
    return fn


# ------------------------------------------------------------------ 造例
def make_case(n, rng, cond=1.0):
    """与 verify_chain.py 同构：正交相似 → 对称化 → 过一遍 float32（模拟平台输入）。"""
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    if cond <= 1.0:
        lam = np.sort(rng.uniform(-9.0, 9.0, n))
    else:
        mag = np.logspace(0.0, np.log10(cond), n)
        lam = np.sort(rng.choice([-1.0, 1.0], n) * mag)
    A = Q @ np.diag(lam) @ Q.T
    A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
    return A


# ------------------------------------------------------------------ 判分
def score(A, w_my, V_my):
    w_my = np.asarray(w_my, dtype=np.float64).ravel()
    V_my = np.asarray(V_my, dtype=np.float64)
    wg, Vg = np.linalg.eigh(A)
    n = A.shape[0]

    # 平台口径：整矩阵逐元素 isclose，不做任何符号/排序对齐
    pr = float(np.isclose(V_my, Vg, rtol=RTOL, atol=ATOL).mean())
    # 诊断口径：每列整体可反号后再比
    sgn = np.sign(np.sum(V_my * Vg, axis=0, keepdims=True))
    sgn[sgn == 0] = 1.0
    pr_al = float(np.isclose(V_my * sgn, Vg, rtol=RTOL, atol=ATOL).mean())
    # 反号列数（对齐后仍失配就不是符号问题）
    neg = int(np.sum(np.sum(V_my * Vg, axis=0) < 0))

    lam = float(np.max(np.abs(w_my - wg) / np.maximum(np.abs(wg), 1e-12)))
    res = float(np.max(np.abs(A @ V_my - V_my * w_my)))
    orth = float(np.max(np.abs(V_my.T @ V_my - np.eye(n))))
    return {"pr": pr, "pr_aligned": pr_al, "neg_cols": neg, "n": n,
            "lam_rel": lam, "res": res, "orth": orth,
            "err_ratio": 1.0 - pr, "pass": (1.0 - pr) <= PASS_ERR}


def run_grid(solver, ns, seeds, bits, eps, cond, tag=""):
    rows = []
    for n in ns:
        for s in range(seeds):
            rng = np.random.default_rng(20261012 + 1000 * n + s)
            A = make_case(n, rng, cond)
            R = _mk_R(bits)
            t0 = time.time()
            try:
                w, V = solver(A, R)
                ms = (time.time() - t0) * 1e3
                m = score(A, w, V)
                m.update({"n": n, "seed": 20261012 + 1000 * n + s, "bits": bits,
                          "eps": eps, "cond": cond, "ms": ms, "error": None})
            except Exception as ex:                                     # noqa: BLE001
                m = {"n": n, "seed": 20261012 + 1000 * n + s, "bits": bits, "eps": eps,
                     "cond": cond, "ms": (time.time() - t0) * 1e3,
                     "pr": 0.0, "pr_aligned": 0.0, "neg_cols": n, "lam_rel": float("nan"),
                     "res": float("nan"), "orth": float("nan"), "err_ratio": 1.0,
                     "pass": False, "error": "%s: %s" % (type(ex).__name__, ex)}
            rows.append(m)
            print("  %-14s n=%-3d seed=%-8d pr=%.6f  pr_al=%.6f  反号=%d/%d  λrel=%.1e  %6.0f ms%s"
                  % (tag, n, m["seed"], m["pr"], m["pr_aligned"], m["neg_cols"], n,
                     m["lam_rel"], m["ms"], ("  ⚠ " + m["error"]) if m["error"] else ""))
    return rows


def _mk_R(bits):
    def R(x):
        v = np.float64(x)
        if v == 0.0 or not np.isfinite(v):
            return float(v)
        if bits >= 53:
            return float(v)
        drop = 52 - (bits - 1)
        mask = np.int64(-1) << np.int64(drop)
        return float((v.view(np.int64) & mask).view(np.float64))
    return R


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default=str(DEFAULT_IMPL), help="蓝本 .py 路径")
    ap.add_argument("--func", default="solve_full", help="蓝本入口函数 (默认 solve_full)")
    ap.add_argument("--n", default="8,15,16,24,32")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--bits", type=int, default=53, help="尾数截断位（mk_R）；53=不截断")
    ap.add_argument("--eps", default="auto", help="DLAMCH_E 覆盖值；auto=沿用蓝本原值")
    ap.add_argument("--sweep", default="", help="eps 扫描，逗号分隔，如 2.2e-16,1e-5,1e-3")
    ap.add_argument("--cond", type=float, default=1.0, help="条件数上界；1=均匀分布（原口径）")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    impl_path = Path(a.impl).expanduser()
    if not impl_path.exists():
        print("!! 找不到蓝本: %s" % impl_path)
        print("   仓库内现有候选：")
        for p in ROOT.rglob("*chain*.py"):
            print("     " + str(p.relative_to(ROOT)))
        return 2
    if not DEFAULT_IMPL.exists():
        print("注意：默认蓝本 chain_fix.py 不在预期路径，已改用 --impl 指定的文件")

    ns = [int(x) for x in a.n.split(",") if x.strip()]
    if max(ns) > 64:
        print("⚠ n>64 在纯 Python 蓝本上会很慢（n=100 约 10 s/例）")

    print("=" * 96)
    print("蓝本对拍  impl=%s  func=%s  n=%s  seeds=%d  bits=%d  cond=%g"
          % (impl_path.name, a.func, ",".join(map(str, ns)), a.seeds, a.bits, a.cond))
    print("口径：pr = 整矩阵逐元素 isclose(rtol=atol=%g) 匹配率；失配率≤%g 才算 Pass" % (RTOL, PASS_ERR))
    if impl_path.name.startswith("chain_fix") and max(ns) > 25:
        print("注意：chain_fix.py 是 n≤25 的 dsteqr 链（CHANGELOG 定案：n>25 走 dstedc）。")
        print("      n>25 的失配属「超出蓝本验证域」，不能直接当平台信号；仅供参考。")
    print("=" * 96)

    eps_list = []
    if a.sweep:
        eps_list = [float(x) for x in a.sweep.split(",") if x.strip()]
    elif a.eps and a.eps != "auto":
        eps_list = [float(a.eps)]
    else:
        eps_list = [None]

    all_rows = []
    sweep_summary = []
    for eps in eps_list:
        mod, patched = load_impl(impl_path, eps)
        if eps is not None and not patched:
            print("⚠ 未能在源码里定位 EPS 赋值，--eps 未生效（检查蓝本实现）")
        solver = get_solver(mod, a.func)
        tag = ("eps=%.1e" % eps) if eps is not None else "eps=原值"
        rows = run_grid(solver, ns, a.seeds, a.bits, eps, a.cond, tag)
        all_rows.extend(rows)
        agg_pr = float(np.mean([r["pr"] for r in rows]))
        agg_neg = int(sum(r["neg_cols"] for r in rows))
        tot_col = int(sum(r["n"] for r in rows))
        sweep_summary.append({"eps": eps, "mean_pr": agg_pr, "neg_cols": agg_neg,
                              "cols": tot_col, "n_cases": len(rows),
                              "n_pass": int(sum(1 for r in rows if r["pass"]))})
        print("  → %-14s 均值 pr=%.6f  失配率=%.4f%%  反号列=%d/%d  Pass=%d/%d\n"
              % (tag, agg_pr, 100 * (1 - agg_pr), agg_neg, tot_col,
                 sweep_summary[-1]["n_pass"], len(rows)))

    # ---- 汇总
    print("=" * 96)
    if len(sweep_summary) > 1:
        print("EPS 扫描曲线（同一批用例，只换 EPS）")
        print("  %-12s %10s %10s %12s %8s" % ("eps", "均值pr", "失配率", "反号列", "Pass"))
        for s in sweep_summary:
            print("  %-12s %10.6f %9.4f%% %7d/%-4d %5d/%d"
                  % ("原值" if s["eps"] is None else "%.1e" % s["eps"], s["mean_pr"],
                     100 * (1 - s["mean_pr"]), s["neg_cols"], s["cols"], s["n_pass"], s["n_cases"]))
        mono = [s["mean_pr"] for s in sweep_summary]
        print("  判读：均值 pr 随 eps 单调下降 ⇒ 该杠杆真实存在；全平 ⇒ 本批用例对 eps 不敏感")

    bad = [r for r in all_rows if not r["pass"]]
    print("\n结论：%d 例中 %d 例未达 Pass 门槛（失配率 > %g）" % (len(all_rows), len(bad), PASS_ERR))
    if bad:
        kinds = {}
        for r in bad:
            key = "纯符号（逐列反号即可修复）" if r["pr_aligned"] >= 1.0 - PASS_ERR else "真数值"
            kinds[key] = kinds.get(key, 0) + 1
        for k, v in kinds.items():
            print("  - %s 类失配: %d 例" % (k, v))
        worst = min(bad, key=lambda r: r["pr"])
        print("  最差: n=%d seed=%d pr=%.6f（反号 %d 列；把每列反号后 pr=%.6f）"
              % (worst["n"], worst["seed"], worst["pr"], worst["neg_cols"], worst["pr_aligned"]))
    print("=" * 96)

    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(
            {"impl": str(impl_path), "func": a.func, "bits": a.bits, "cond": a.cond,
             "tol": RTOL, "pass_err": PASS_ERR, "rows": all_rows, "sweep": sweep_summary},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print("json -> %s" % a.json)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
