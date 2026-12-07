# -*- coding: utf-8 -*-
"""selftest.py —— **自证这个 checker 有效**：拿故意做错的数据喂 compare.py。

一个对拍脚本最危险的失败模式不是"报错"，而是"什么都 PASS"。
本文件用 11 组已知答案的输入（该过的过、该挂的挂）验证 `compare.py` 的判别力，
最后打印一张 `预期 vs 实际` 表 —— 这张表就是交付的核心价值。

覆盖的关键点：
  * 特征值整体偏移                      → FAIL（C1）
  * 特征向量少正交化（薄余量 / 超门限）  → PASS_THIN_MARGIN / FAIL（C2）
  * 特征向量整列变号                    → PASS（符号自由，**绝不能**因此判挂）
  * 特征向量列顺序错                    → FAIL（C1+C3）
  * 三对角化漏 α/C 项（W571x_WY_FORMULA §3.3 的错误签名） → FAIL（C3 + D1 增大）
  * dlarft 里 tau 当 1                  → FAIL（C2）
  * 重根子空间内旋转                    → PASS（单列匹配会掉，但子空间匹配不掉）
  * 跨简并簇交换列                      → FAIL
  * NaN                                 → FAIL（硬失败，不许当"零误差"）
  * hostsim 原生 .bin dump 通道          → PASS（证明 dump 契约可用）

用法：
    py -3 selftest.py            # 全跑，末行给出结论，异常退出码 ≠0
    py -3 selftest.py -v         # 打印每组的三项判据明细
"""
from __future__ import annotations

import argparse
import io
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

import compare as CMP
import gen_golden as GG
import oracle_data as OD
import wy_ref

# --------------------------------------------------------------- 构造工具
def golden_from_matrix(A, name="adhoc", n=None, uplo=0, family="adhoc",
                       tc=99, batch=1, panel_b=32):
    """把任意对称矩阵包成一个 golden dict（结构同 gen_golden.build_golden 产出）。"""
    A = np.asarray(A, dtype=np.float64)
    A = (A + A.T) / 2
    n = A.shape[0] if n is None else n
    wy = wy_ref.eigh_via_wy(A, b=panel_b)
    import scipy.linalg as sla
    w_s, V_s = sla.eigh(A)
    A_in = np.tril(A.astype(np.float32)) + np.tril(A.astype(np.float32), -1).T
    if uplo == 0:
        A_inn = A_in.copy()
        A_inn[np.triu_indices(n, 1)] = 1e6
    else:
        A_inn = A_in.copy()
        A_inn[np.tril_indices(n, -1)] = 1e6
    own = wy_ref.resid(A, wy["lam"], wy["V"])
    return dict(A_in=A_inn.astype(np.float32), A_eff=A, lam=wy["lam"],
                lam_scipy=w_s, V=wy["V"], d=wy["d"], e=wy["e"], Q=wy["Q"],
                tc=np.int64(tc), n=np.int64(n), batch=np.int64(batch),
                uplo=np.int64(uplo), family=np.str_(family), seed=np.int64(0),
                gen_version=np.str_(wy_ref.ORACLE_VERSION + "+selftest"),
                orth=np.float64(own["orth"]), rec=np.float64(own["rec"]),
                tridiag_res=np.float64(wy["diag"]["tridiag_res"]),
                _name=name)


def write_kernel_npz(path, W, V, d=None, e=None, Q=None, A=None):
    """按 dump 契约写一份 kernel 输出（npz 形态）。"""
    W = np.asarray(W, np.float64)
    V = np.asarray(V, np.float64)
    if W.ndim == 1:
        W = W[None]
    if V.ndim == 2:
        V = V[None]
    kw = dict(W=W, V=V)
    if d is not None:
        kw.update(d=np.asarray(d, np.float64), e=np.asarray(e, np.float64),
                  Q=np.asarray(Q, np.float64))
    if A is not None:
        kw["A"] = np.asarray(A, np.float32)
    np.savez(str(path), **kw)
    return path


def write_kernel_bin(path, n, batch, A, W, V):
    """按 run.py:147-157 / host_main.cpp 的格式写原生 dump（主通道）。"""
    A = np.ascontiguousarray(A, np.float32)
    W = np.ascontiguousarray(W, np.float32)
    V = np.ascontiguousarray(V, np.float32)
    assert A.shape == (batch, n, n) and W.shape == (batch, n) and V.shape == (batch, n, n)
    Path(path).write_bytes(struct.pack("<2i", n, batch)
                           + A.astype("<f4").tobytes() + W.astype("<f4").tobytes()
                           + V.astype("<f4").tobytes())
    return path


def broadcast(g, W, V):
    """把单片的 (W,V) 广播到 golden 的 batch。"""
    b = int(g["batch"]) if np.ndim(g["batch"]) == 0 else 1
    W = np.asarray(W, np.float64)
    V = np.asarray(V, np.float64)
    W = W[None] if W.ndim == 1 else W
    V = V[None] if V.ndim == 2 else V
    if W.shape[0] == 1 and b > 1:
        W = np.repeat(W, b, axis=0)
        V = np.repeat(V, b, axis=0)
    return W, V


def scaled_col(V, j, factor):
    W = V.copy()
    W[:, j] *= factor
    return W


def orth_of(V):
    n = V.shape[0]
    return float(np.linalg.norm(V.T @ V - np.eye(n), "fro"))


# --------------------------------------------------------------- 主测试
def main(argv=None):
    ap = argparse.ArgumentParser(description="eigh oracle checker 自证")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--keep", action="store_true", help="保留临时目录")
    a = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="eigh_oracle_selftest_"))
    n = 16                                     # 小 n：快，且足够暴露所有错误
    g = GG.build_golden(1, n, 1, 0, "random", 12345, panel_b=32)
    g["_name"] = "tc01/random"
    gl = g["lam"]
    gV = g["V"]

    # 一个**精确重根**的矩阵（4 簇 × 8 重），专门验简并子空间语义
    rng = np.random.default_rng(7)
    Q0, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    dg = np.repeat(np.array([1.0, 2.0, 3.0, 5.0]), 8)
    Adeg = (Q0 * dg) @ Q0.T
    gdeg = golden_from_matrix(Adeg, name="deg32", family="exact-degenerate")
    ndeg = 32

    rows = []
    failures = []
    last = {}

    def run(tag, gold, W, V, expect, note, tri=None, use_bin=False):
        """跑一次 compare 并断言分级。tri=(d,e,Q) 时走"扩展 dump"通道。"""
        if use_bin:
            A_exp = CMP.expand_input(gold)
            Wb, Vb = broadcast(gold, W, V)
            kpath = write_kernel_bin(
                tmp / (tag + ".bin"), int(gold["n"]), int(gold["batch"]), A_exp,
                Wb, Vb)
        else:
            Wb, Vb = broadcast(gold, W, V)
            kw = {}
            if tri is not None:
                kw = dict(d=tri[0], e=tri[1], Q=tri[2])
            kpath = write_kernel_npz(tmp / (tag + ".npz"), Wb, Vb, **kw)
        gpath = tmp / (tag + ".golden.npz")
        np.savez_compressed(gpath, **{k: v for k, v in gold.items()
                                      if not k.startswith("_")})
        try:
            ker = CMP.load_kernel_output(kpath)
            ker["_path"] = str(kpath)
            gg = CMP.load_golden(gpath)
            gg["_path"] = str(gpath)
            res, r = CMP.compare(gg, ker)
            grade = res["grade"]
            worst = res["criteria"]
            detail = ("λ=%.1f×  正交=%.1f×  重构=%.1f×  D1=%.2e[%s]  "
                      "min列=%.2f  子空间=%.2f"
                      % (worst["lambda_eig"]["ratio"], worst["orthogonality"]["ratio"],
                         worst["reconstruction"]["ratio"],
                         res["diagnostics"]["tridiag_res"],
                         "kernel 前端" if res["diagnostics"]["tridiag_source"]
                         == "kernel tridiagonalizer" else "Λ,V 代理",
                         res["diagnostics"]["min_col_match"],
                         res["diagnostics"]["min_subspace_match"]))
        except Exception as ex:                                  # noqa: BLE001
            grade, detail, res = "EXCEPTION", repr(ex), None
        last[tag] = res
        ok = (grade == expect)
        rows.append(dict(tag=tag, expect=expect, grade=grade, ok=ok,
                         note=note, detail=detail))
        if not ok:
            failures.append(tag)
        mark = "✓" if ok else "✗"
        print("%s %-22s 预期 %-16s 实际 %-16s | %s" % (mark, tag, expect, grade, note))
        if a.verbose:
            print("    " + detail)
        return grade

    print("=" * 118)
    print("selftest —— 用故意做错的数据验证 compare.py 的判别力（n=%d，%s 族）"
          % (n, g["family"]))
    print("=" * 118)

    # 1 自洽
    run("01-identity", g, gl, gV, CMP.OK_M, "golden 喂回自己：必须 PASS 且余量大")
    # 2 原生 bin 通道
    run("02-identity-bin", g, gl, gV, CMP.OK_M, "hostsim .bin 主通道 + A 回显 100%",
        use_bin=True)
    # 3 特征值偏移
    run("03-lam-shift", g, gl + 1e-2, gV, CMP.FAIL, "λ 整体 +1e-2：C1 必须抓")
    # 4 薄余量（只把第 0 列放大 2.5e-5 ⇒ ‖VᵀV−I‖≈5e-5，判据 1e-4 的 2× 余量）
    run("04-orth-thin", g, gl, scaled_col(gV, 0, 1.0 + 2.5e-5), CMP.THIN_M,
        "少正交化，余量 ~2× <3× ⇒ PASS_THIN_MARGIN（不许报 FAIL）")
    # 5 超门限
    run("05-orth-fail", g, gl, scaled_col(gV, 0, 1.0 + 2e-4), CMP.FAIL,
        "同一手法放大 8× ⇒ 正交超门限，必须 FAIL")
    # 6 列变号（自由）
    Vf = gV.copy()
    Vf[:, 1::2] *= -1.0
    run("06-col-signflip", g, gl, Vf, CMP.OK_M,
        "奇数列整体变号：**绝不能**判挂（符号是自由的）")
    # 7 列顺序错
    Vs = gV.copy()
    Vs[:, [0, 1]] = Vs[:, [1, 0]]
    run("07-col-swap", g, gl, Vs, CMP.FAIL,
        "交换两列（λ 仍升序）：C1 抓不到，必须靠 C3/子空间匹配抓住")
    # 8 漏 α/C 项（前端公式缺项，走完整后端）
    gbad = GG.build_golden(1, n, 1, 0, "random", 12345, panel_b=32)
    wbad = wy_ref.eigh_via_wy(gbad["A_eff"], b=32, variant="no_C")
    run("08-wy-no-C", g, wbad["lam"], wbad["V"], CMP.FAIL,
        "块尾 W 漏 ½VC 项（W571x_WY_FORMULA §3.3）：C3 必须抓")
    # 8b 同一错误，但 kernel 额外 dump 了自己的三对角化前端 ⇒ D1 走 kernel 路径
    run("08b-no-C-tridump", g, wbad["lam"], wbad["V"], CMP.FAIL,
        "同上，但带 (d,e,Q) 扩展 dump：D1 直接暴露前端残差",
        tri=(wbad["d"], wbad["e"], wbad["Q"]))
    # 9 tau:=1
    wt1 = wy_ref.eigh_via_wy(g["A_eff"], b=32, variant="tau1")
    run("09-wy-tau1", g, wt1["lam"], wt1["V"], CMP.FAIL, "dlarft 里 tau 当 1：C2 必须抓")
    # 10 重根子空间内旋转（自由）
    lam_deg = gdeg["lam"]
    R = np.eye(ndeg)
    for (i0, i1) in CMP._clusters(lam_deg, 1e-5)[0]:
        if i1 - i0 > 1:
            X = np.random.default_rng(i0).standard_normal((i1 - i0, i1 - i0))
            Qq, _ = np.linalg.qr(X)
            R[i0:i1, i0:i1] = Qq
    Vdeg_rot = gdeg["V"] @ R
    run("10-deg-subspace-rot", gdeg, lam_deg, Vdeg_rot, CMP.OK_M,
        "重根子空间内任意旋转：单列匹配会掉，但必须 PASS")
    # 11 跨簇交换（半存输入用法错）
    Vmix = gdeg["V"].copy()
    Vmix[:, [0, 8]] = Vmix[:, [8, 0]]
    run("11-deg-cross-cluster", gdeg, lam_deg, Vmix, CMP.FAIL,
        "跨简并簇交换列 ⇒ λ 对不上，必须 FAIL")
    # 12 NaN
    Vnan = gV.copy()
    Vnan[3, 3] = np.nan
    run("12-nan", g, gl, Vnan, CMP.FAIL, "NaN 必须硬失败（不许被当成零误差）")

    # ------------------------------------------------ 预期 vs 实际 汇总表
    print("\n" + "=" * 118)
    print("预期 vs 实际（这张表就是交付本身）")
    print("=" * 118)
    print("%-3s %-22s %-16s %-16s %-4s %s"
          % ("#", "用例", "预期", "实际", "", "说明"))
    print("-" * 118)
    for i, r in enumerate(rows, 1):
        print("%-3d %-22s %-16s %-16s %-4s %s"
              % (i, r["tag"], r["expect"], r["grade"], "✓" if r["ok"] else "✗✗",
                 r["note"]))
    print("-" * 118)
    npass = sum(1 for r in rows if r["ok"])
    print("断言: %d/%d 通过" % (npass, len(rows)))

    # 额外断言：几个关键诊断量的语义（分级表只看 PASS/FAIL 是不够的）
    print("\n关键语义断言：")
    r10 = last.get("10-deg-subspace-rot")
    if r10:
        mc = r10["diagnostics"]["min_col_match"]
        ms = r10["diagnostics"]["min_subspace_match"]
        ok10 = (mc < 0.9) and (ms > 0.999)
        print("  %s 重根旋转后 min|列匹配|=%.2f（≪1，说明拿单列比较当判据会把正确 "
              "kernel 判死），min|简并子空间|=%.3f（≈1，说明子空间判据是对的）"
              % ("✓" if ok10 else "✗", mc, ms))
        if not ok10:
            failures.append("10-semantics")
    r04 = last.get("04-orth-thin")
    if r04:
        ok04 = r04["grade"] == CMP.THIN_M and 1.0 < r04["slack"] < 3.0
        print("  %s 薄余量用例 slack=%.2f× 落在 (1,3) 且分级为 PASS_THIN_MARGIN "
              "—— 若报 PASS_MARGIN_OK，实现者会误以为重根谱稳过"
              % ("✓" if ok04 else "✗", r04["slack"]))
        if not ok04:
            failures.append("04-semantics")
    r08b = last.get("08b-no-C-tridump")
    r08 = last.get("08-wy-no-C")
    if r08b and r08:
        ok08 = (r08b["diagnostics"]["tridiag_res"] > 1e-3
                and r08b["diagnostics"]["tridiag_source"] == "kernel tridiagonalizer")
        print("  %s 扩展 dump 生效：tridiag_source=%s，D1=%.2e（前端残差被单独暴露）"
              % ("✓" if ok08 else "✗", r08b["diagnostics"]["tridiag_source"],
                 r08b["diagnostics"]["tridiag_res"]))
        if not ok08:
            failures.append("08b-semantics")

    # ------------------------------------------------ 签名表（前端故障）
    print("\n前端错误签名（n=%d, b=32；结构与 W571x_WY_FORMULA.md §3.3 PART5 一致，"
          "但该表用的是 b=4 + dense_sym，故**数值不同、只比结构**）:" % n)
    print("  %-34s %-14s %-14s %s" % ("变体", "‖T−QᵀAQ‖/‖A‖", "max|Δd|", "预期结构"))
    ref_d, ref_e = g["d"], g["e"]
    struct = {"correct": "≈1e-16", "no_C": "≫1e-2（缺四阶项）",
              "no_T": "比 no_C 更大（缺 T）", "tau1": "正交性同时崩"}
    for var in wy_ref.VARIANTS:
        w = wy_ref.eigh_via_wy(g["A_eff"], b=32, variant=var)
        print("  %-34s %-14.3e %-14.3e %s"
              % (var, w["diag"]["tridiag_res"],
                 float(np.max(np.abs(w["d"] - ref_d), initial=0.0)), struct[var]))

    if not a.keep:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("\n临时目录保留: %s" % tmp)

    print("\n" + "=" * 118)
    if failures:
        print("结论：✗ 自检未通过，失败用例 %s" % failures)
        return 1
    print("结论：✓ 全部 %d 组断言通过 —— compare.py 抓得住错、也放得过自由度。"
          % len(rows))
    return 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.exit(main())
