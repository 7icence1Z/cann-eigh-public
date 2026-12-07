# -*- coding: utf-8 -*-
"""n=200 逐相指令计数模型（只读分析，不改 kernel）。
数据来源：work\w646\pkgB1\op_kernel\linalg_eigh.cpp (md5 b86cd8eb...)
路径：n2Ub -> M1DN2Solve，parOk 取决于 batch，见报告 §6。
"""
import numpy as np

N = 200
PAD = 200  # M1DSmPad(200)=200


def tridiag_counts(n):
    """M1DN2Solve:4586-4633 逐 k 计数。返回 (vec_ops, scalar_reads, flag_pairs)。"""
    vec = 0
    rd = 0
    flags = 0
    for k in range(0, n - 2):          # k = 0 .. n-3
        m = n - k
        vec += 3 + (m - 2) + 3 + 2 * (m - 1)   # 3 fixed + c-loop + 3 fixed + i-loop
        rd += (m - 2) + 2 * (m - 1) + 2 * (m - 1)
        flags += 4
    return vec, rd, flags


def back_counts(n):
    """M1DN2Solve:4945-4975 (parNb=false) 逐 k 计数。"""
    axpy = 0
    s_v = 0
    v_s = 0
    muls = 0
    for k in range(0, n - 2):
        m = n - k
        muls += 1
        axpy += (m - 2) + (m - 1)
        v_s += 1
        s_v += (m - 1)
    return muls + axpy, axpy, s_v, v_s


def ql_rotations(n, trials=8, seed=20261104, cap=40):
    """逐字复刻 4828-4848（parNb=false 分支）的隐式 QL 标量递推，统计旋转次数。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(trials):
        # 用真实 Householder 三对角化产生的 d/e 量级：d 为特征值量级，e 为 O(1)
        d = rng.standard_normal(n) * 3.0
        e = np.abs(rng.standard_normal(n)) * 0.7
        rot = 0
        for t in range(n - 1, 0, -1):
            it = 0
            done = False
            while not done:
                L = t
                dcurL = abs(d[t])
                while L >= 1:
                    dprev = abs(d[L - 1])
                    dd = dprev + dcurL
                    if abs(e[L - 1]) + dd == dd:
                        break
                    dcurL = dprev
                    L -= 1
                if L == t:
                    done = True
                    break
                it += 1
                if it > cap:
                    break
                et1 = e[t - 1]
                dlt = d[t - 1] - d[t]
                rr = np.hypot(dlt, 2.0 * et1)
                g = d[L] - d[t] + 2.0 * et1 * et1 / (((rr if dlt >= 0 else -rr)) + dlt)
                s = 1.0
                c = 1.0
                p = 0.0
                zero = False
                dcur = d[L]
                dnext = d[L + 1]
                for i in range(L, t):
                    rot += 1
                    ei = e[i]
                    f = s * ei
                    b = c * ei
                    r = np.hypot(f, g)
                    if i > L:
                        e[i - 1] = r
                    if r == 0.0:
                        d[i] = dcur - p
                        zero = True
                        break
                    s = f / r
                    c = g / r
                    di = dcur
                    d1 = dnext
                    if i + 2 <= t:
                        dnext = d[i + 2]
                    dcur = d1
                    g = di - p
                    r2 = (d1 - g) * s + 2.0 * c * b
                    p = s * r2
                    d[i] = g + p
                    g = c * r2 - b
                if not zero:
                    d[t] = d[t] - p
                    e[t - 1] = g
        out.append(rot)
    return out


def main():
    tv, tr, tf = tridiag_counts(N)
    bv, baxpy, bsv, bvs = back_counts(N)
    rot = ql_rotations(N)
    print(f"n={N}  tridiag: vec={tv}  scalar_reads={tr}  flag_pairs={tf}")
    print(f"n={N}  backtrans: vec={bv} (axpy={baxpy})  S_V_pairs={bsv}  V_S_pairs={bvs}")
    print(f"n={N}  QL rotations: {rot}  mean={np.mean(rot):.0f}")
    print(f"n={N}  QL vec ops = 4*rot = {4*np.mean(rot):.0f}")
    # 其它相
    sym = N * (N + 1) // 2          # 4577-4583 对称化: 每对 1 Get + 2 Set
    ray = N * N                     # 4870-4882 Rayleigh 商
    srt = N * (N - 1) // 2          # 4884-4900 选择排序比较
    seg5 = N * 3 + (N // 16) * ((N // 16 + 1) // 2) * 2   # 4904 Seg5
    print(f"symmetrize scalar UB accesses = {sym} pairs -> {3*sym} ops")
    print(f"Rayleigh scalar reads = {ray}; sort compares = {srt}")
    print(f"seg5 vec ops ~= {seg5}")
    tot_vec = tv + bv + 4 * np.mean(rot) + seg5 + 400
    print(f"\nTOTAL vector instrs ~= {tot_vec:.0f} (width {PAD})")
    lanes = 64
    cyc_per_instr = -(-PAD // lanes)
    print(f"pure vector ALU cycles (>= {cyc_per_instr}/instr) = {tot_vec*cyc_per_instr:.0f}")
    for unit_cyc in (1800, 1983):
        tot_units = 12499.16
        tot_cyc = tot_units * unit_cyc
        print(f"\n[unit={unit_cyc}cyc] 我方 t={tot_units} -> {tot_cyc:.3g} cycles"
              f" -> 每 vector instr 摊销 {tot_cyc/tot_vec:.0f} cycles")
        print(f"   纯 ALU 占比 = {tot_vec*cyc_per_instr/tot_cyc*100:.2f}%")
        # 排空账：S_V 对 353 cycles
        drain = bsv * 353
        print(f"   后排 S_V {bsv} 对 x 353cyc = {drain:.3g} cycles = {drain/tot_cyc*100:.1f}% of t"
              f"  ({drain/unit_cyc:.0f} 榜面单位)")


if __name__ == "__main__":
    main()
