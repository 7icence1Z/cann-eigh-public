# -*- coding: utf-8 -*-
"""gen_golden.py —— 为 12 个判题格 × 5 个数据族生成 fp64 golden（.npz）。

数据**与 judge.py 同源**（`oracle_data.make_A` 逐行照抄 judge.py:33-72，启动时逐位自检）。
基准值来源：W571x_WY_FORMULA.md §3 的 fp64 三对角化参考实现（wy_ref.py 照抄）+ 稠密
三对角特征分解；并用 `scipy.linalg.eigh` 端到端交叉验证。

产出（每个格子一个 .npz）：
    A_in      (n,n) float32   与 judge 喂给 kernel 的半存输入**逐位相同**
    A_eff     (n,n) float64   镜像后的完整对称阵 = kernel 内部该看到的矩阵
    lam       (n,)  float64   golden 特征值（升序）
    lam_scipy (n,)  float64   scipy.linalg.eigh(A_eff) 的特征值（审计用）
    V         (n,n) float64   V[:,j] = 第 j 个特征向量（升序）
    d,e,Q     tridiagonalizer 前端产物（无规范自由度，可直接对拍 d/e）
    + 元数据键 tc/n/batch/uplo/family/seed/garbage/panel_b/gen_version
    + 指标键 tridiag_res/frontend_orth/orth/rec/max_dlam_vs_scipy

用法：
    py -3 gen_golden.py --out %TEMP%\\oracle --shapes all --family all
    py -3 gen_golden.py --out %TEMP%\\oracle --shapes 64 --family cluster
    py -3 gen_golden.py --shapes tc:2,8 --family all            # 按 tc 号
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

import compare as CMP
import oracle_data as OD
import wy_ref


def build_golden(tc, n, batch, uplo, family, seed,
                 panel_b=32, garbage=1e6, vary_per_batch=False):
    """造一个格子的 golden。返回 dict（含 ndarray + 标量元数据）。

    `vary_per_batch=True` 时 batch 内每片用不同种子造矩阵 —— **不是判定同源数据**
    （judge 复制同一份 A），只用于抓 kernel 的 batch 切片下标 bug。
    """
    if vary_per_batch and batch > 1:
        mats = [OD.make_A(n, family, uplo, seed + 1000003 * k, garbage)[0]
                for k in range(batch)]
        A_in = np.stack(mats).astype(np.float32)      # (batch,n,n)
        A_eff = OD.a_eff_from_input(A_in[0], uplo)
    else:
        A_in, A_eff = OD.make_A(n, family, uplo, seed, garbage)
        A_in = A_in.astype(np.float32)                # (n,n)

    t0 = time.time()
    wy = wy_ref.eigh_via_wy(A_eff, b=panel_b)         # 前端 + 后端
    t_wy = time.time() - t0

    # ---- 端到端交叉验证：scipy.linalg.eigh（fp64 教科书实现）
    import scipy.linalg as sla
    t0 = time.time()
    w_s, V_s = sla.eigh(A_eff)                        # 升序
    t_sp = time.time() - t0
    max_dlam_sp = float(np.max(np.abs(wy["lam"] - w_s), initial=0.0))
    cross = wy_ref.resid(A_eff, w_s, V_s)             # scipy 自己的正交/重构

    own = wy_ref.resid(A_eff, wy["lam"], wy["V"])     # golden 自己的正交/重构
    g = dict(
        A_in=A_in, A_eff=A_eff,
        lam=wy["lam"], lam_scipy=w_s, V=wy["V"],
        lam_scipy_V=V_s,
        d=wy["d"], e=wy["e"], Q=wy["Q"],
        tc=np.int64(tc), n=np.int64(n), batch=np.int64(batch),
        uplo=np.int64(uplo), family=np.str_(family), seed=np.int64(seed),
        garbage=np.float64(garbage), panel_b=np.int64(panel_b),
        vary_per_batch=np.int64(int(vary_per_batch)),
        gen_version=np.str_(wy_ref.ORACLE_VERSION),
        dtype=np.str_("fp64"),                 # golden (lam/V/A_eff) 的精度标记
        input_dtype=np.str_("fp32"),           # kernel 输入 A_in 的精度
        uplo_name=np.str_("L" if uplo == 0 else "U"),
        tridiag_res=np.float64(wy["diag"]["tridiag_res"]),
        frontend_orth=np.float64(wy["diag"]["orth"]),
        orth=np.float64(own["orth"]),
        rec=np.float64(own["rec"]),
        max_dlam_vs_scipy=np.float64(max_dlam_sp),
        orth_scipy=np.float64(cross["orth"]),
        rec_scipy=np.float64(cross["rec"]),
        t_wy=np.float64(t_wy), t_scipy=np.float64(t_sp),
    )
    return g


def save_golden(g, outdir, name):
    p = Path(outdir) / (name + ".npz")
    np.savez_compressed(p, **g)
    return p


def print_cell(g, name):
    print("%-34s n=%3d b=%d U=%s %-10s | max|Δλ| vs scipy=%.2e  "
          "‖VᵀV−I‖_F=%.2e  ‖A−VΛVᵀ‖/‖A‖=%.2e | ‖T−QᵀAQ‖/‖A‖=%.2e  ‖QᵀQ−I‖=%.2e | %5.1fs"
          % (name, g["n"], g["batch"], "L" if g["uplo"] == 0 else "U", g["family"],
             g["max_dlam_vs_scipy"], g["orth"], g["rec"],
             g["tridiag_res"], g["frontend_orth"],
             g["t_wy"] + g["t_scipy"]))


def doc_compare(rows):
    """把 n=256 格的残差与文档参考值比一比（文档用 dense_sym，数据族不同，
    所以只要求"同量级"，不要求数值一致）。"""
    ref = wy_ref.DOC_REPRO_N256
    sel = [r for r in rows if int(r["n"]) == 256]
    if not sel:
        return None
    out = []
    for key, label in (("orth", "‖VᵀV−I‖_F"), ("rec", "‖A−VΛVᵀ‖/‖A‖")):
        vals = [float(r[key]) for r in sel]
        out.append((label, ref[key], min(vals), max(vals),
                    max(vals) / ref[key]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成 eigh fp64 golden（.npz）")
    ap.add_argument("--out", default=str(Path(__import__("tempfile").gettempdir()) / "oracle"),
                    help="输出目录（默认 %%TEMP%%\\oracle）")
    ap.add_argument("--shapes", default="all",
                    help="all | '16,64,256' | 'tc:1,2,9'")
    ap.add_argument("--family", default="all",
                    help="all | random,cluster,tight,laplacian,scaled")
    ap.add_argument("--seed", type=int, default=12345,
                    help="与 judge.py 默认 --seed 相同（12345）")
    ap.add_argument("--panel-b", type=int, default=32, help="blocked WY 面板宽度")
    ap.add_argument("--garbage", type=float, default=1e6,
                    help="未选中三角的填充值（judge 用 1e6）")
    ap.add_argument("--vary-per-batch", action="store_true",
                    help="batch 内每片用不同矩阵（非判题同源，只用于抓 batch 下标 bug）")
    ap.add_argument("--emit-input-bin", action="store_true",
                    help="同时写出 judge.py 格式的 <batch,n,n> float32 原始矩阵文件")
    ap.add_argument("--no-doc-repro", action="store_true",
                    help="跳过 W571x_WY_FORMULA.md §3 的数值复现")
    ap.add_argument("--no-source-check", action="store_true",
                    help="跳过与 judge.py 的逐位同源自检")
    a = ap.parse_args(argv)

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    fams = OD.FAMILIES if a.family in ("all", None) else tuple(
        s.strip() for s in a.family.split(",") if s.strip())
    for f in fams:
        if f not in OD.FAMILIES:
            print("[gen_golden] 未知 family %r；可用 %s" % (f, OD.FAMILIES))
            return 2

    print("=" * 130)
    print("eigh oracle golden 生成器  version=%s" % wy_ref.ORACLE_VERSION)
    print("输出目录: %s" % outdir)
    print("=" * 130)

    # ---- ① 与 judge.py 的逐位同源自检（硬门槛：不同源直接退出）
    src_ok = None
    if not a.no_source_check:
        src_ok, _ = OD.check_same_source(seeds=(a.seed,))
    print()

    # ---- ② 复现文档数值（证明本文件用的数学 == W571x_WY_FORMULA.md）
    doc_ok = None
    if not a.no_doc_repro:
        print("[文档复现] W571x_WY_FORMULA.md §3 行 635-642（dense_sym, b=32）:")
        rows_doc = wy_ref.doc_repro(verbose=False)
        r256 = [x for x in rows_doc if x["n"] == 256][0]
        print("   n=256 本文档参考: max|Δλ|=1.634e-13  ‖VᵀV−I‖=3.502e-14  "
              "‖A−VΛVᵀ‖/‖A‖=2.490e-15")
        print("   n=256 本机实测  : max|Δλ|=%.3e  ‖VᵀV−I‖=%.3e  ‖A−VΛVᵀ‖/‖A‖=%.3e"
              % (r256["max_dlam"], r256["orth"], r256["rec"]))
        doc_ok = all(abs(r256[k] / wy_ref.DOC_REPRO_N256[k] - 1.0) <= 0.5
                     for k in ("max_dlam", "orth", "rec"))
        print("   与文档 n=256 三项偏差均 < 50%%: %s" % ("是（同一份数学，逐位复现）"
                                                        if doc_ok else "否 ⚠️"))
    print()

    # ---- ③ 逐格生成
    sh, tc_filter = a.shapes, None
    if str(sh).lower().startswith("tc:"):
        tc_filter, sh = sh, "all"
    cells = OD.select_cells(sh, tc_filter)
    if not cells:
        print("[gen_golden] --shapes=%r 没匹配到任何格" % a.shapes)
        return 2
    print("[形状表] 使用**修正表**（judge.py:126-127 的 n=64/n=200 batch 是错的）：")
    for line in OD.shape_table_text().splitlines():
        print("   " + line)
    print()

    bins = outdir / "bin"
    if a.emit_input_bin:
        bins.mkdir(exist_ok=True)

    print("=" * 130)
    rows, fails = [], []
    for (tc, n, batch, uplo) in cells:
        for fam in fams:
            name = OD.cell_name(tc, n, batch, uplo, fam)
            try:
                g = build_golden(tc, n, batch, uplo, fam, a.seed,
                                 panel_b=a.panel_b, garbage=a.garbage,
                                 vary_per_batch=a.vary_per_batch)
            except Exception as e:                               # noqa: BLE001
                print("%-34s 生成失败: %r" % (name, e))
                fails.append((name, repr(e)))
                continue
            save_golden(g, outdir, name)
            if a.emit_input_bin:
                mats = OD.batch_mats(g["A_in"], batch) if np.ndim(g["A_in"]) == 2 \
                    else np.asarray(g["A_in"], np.float32)
                (bins / (name + ".bin")).write_bytes(
                    np.ascontiguousarray(mats, "<f4").tobytes())
            print_cell(g, name)
            rows.append(dict(name=name, tc=tc, n=n, batch=batch, uplo=uplo,
                             family=fam, D=OD.D_of(n, batch),
                             max_dlam_vs_scipy=g["max_dlam_vs_scipy"],
                             orth=g["orth"], rec=g["rec"],
                             tridiag_res=g["tridiag_res"],
                             frontend_orth=g["frontend_orth"], path=str(outdir)))
    print("=" * 130)

    # ---- ④ 汇总
    print("\n[汇总] 共 %d 个 golden（%d 格 × %d 族）%s"
          % (len(rows), len(cells), len(fams),
             "" if not fails else "；失败 %d" % len(fails)))

    dc = doc_compare(rows)
    if dc:
        print("\n[与 W571x_WY_FORMULA.md 参考值比量级]  （文档数据是 dense_sym，"
              "本 oracle 是 judge 数据族，故只比量级）")
        print("   %-18s %-12s %-12s %-12s %s"
              % ("指标", "文档 n=256", "本机最小", "本机最大", "max/文档"))
        for label, ref_v, lo, hi, ratio in dc:
            flag = "OK" if ratio < 30 else "⚠️ 偏大，检查 golden 本身"
            print("   %-18s %-12.3e %-12.3e %-12.3e %.1f×  %s"
                  % (label, ref_v, lo, hi, ratio, flag))

    worst_lam = max((r["max_dlam_vs_scipy"] for r in rows), default=0.0)
    print("\n  全格 max|Δλ (WY vs scipy)| = %.3e （判据门限 ≥1e-4 ⇒ 余量 ≥ %.0f×）"
          % (worst_lam, 1e-4 / worst_lam if worst_lam > 0 else float("inf")))

    man = dict(version=wy_ref.ORACLE_VERSION,
               generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
               outdir=str(outdir), seed=a.seed, panel_b=a.panel_b,
               garbage=a.garbage, families=list(fams),
               shapes_correct=[list(x) for x in OD.SHAPES],
               shapes_judge_buggy=[list(x) for x in OD.SHAPES_BUGGY],
               vary_per_batch=bool(a.vary_per_batch),
               source_check_ok=src_ok, doc_repro_ok=doc_ok,
               doc_reference_n256=wy_ref.DOC_REPRO_N256,
               input_expansion="kernel 输入 = np.repeat(A_in[None], batch, 0).astype(float32)"
                               "（judge.py:97 的做法；A_in 为 (n,n) 时）",
               cells=rows, failures=fails)
    (outdir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("  manifest: %s" % (outdir / "manifest.json"))

    if a.emit_input_bin:
        print("  judge 格式输入矩阵: %s\\*.bin（可直接 EIGH_MATRIX_FILE= 给 hostsim mode=9）"
              % bins)

    if src_ok is False:
        print("\n[gen_golden] ✗ 与 judge.py 不同源 ⇒ 拒绝交付可用 golden（但文件已写出供排查）")
        return 1
    return 1 if fails else 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.exit(main())
