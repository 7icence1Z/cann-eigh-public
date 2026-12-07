# -*- coding: utf-8 -*-
"""
cost_model.py -- eigh lambda-phase cost model (dependency-statement + critical-path).

Two candidate schemes for the eigenvalue phase, same platform, same unit (one
*dependent* vector statement on one AIV core):

  A  Sturm bisection / inverse iteration (the current path for n>=49) or the
     implicit QL actually shipped for n<=16.
     Cost = R sweeps x n rows of a serial recurrence.  Nothing inside one
     matrix is parallel; the 64 lanes carry the n eigenvalues.

  B  divide & conquer (dlaed0 tree).  Cost = sum of statement counts over the
     tree, wall clock bounded below by max(critical path, work / s).

Platform constants (given / measured, not re-derived here)
  f          = 1.8 GHz
  ns/stmt    = 17.7 ns     one dependent vector statement, 64 fp32 lanes
  lanes      = 64
  flop/stmt  = 128         GEMM statement = 64 lanes x 2 flop
  floor      = 5.8 us      launch floor (measured 5.5~6.0)

Model
  T_serial = CP * 17.7 ns                    (CP = critical path in statements)
  T_work   = W  * 17.7 ns / s                (s = AIV cores inside ONE matrix)
  T        = T_serial_or_work (+ bottom) + barriers + floor

This is a LOWER BOUND on the lambda phase: it ignores the scalar engine, ILP,
GetValue/ReduceSum round trips, DMA and UB traffic.  See the report, section 1.

Usage
  py -3 cost_model.py --n 64 --scheme A --s 8 --R 15
  py -3 cost_model.py --n 64 --scheme B --s 4 --gemm aiv --bottom scalar
  py -3 cost_model.py --table q1
  py -3 cost_model.py --table all
  py -3 cost_model.py --selftest
"""

from __future__ import annotations

import argparse
import json
import math
import sys

try:  # keep cp936 consoles happy
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ----------------------------------------------------------------------------
# platform constants
# ----------------------------------------------------------------------------
NS_STMT = 17.7          # ns, one dependent vector statement
LANES = 64              # fp32 lanes per vector statement
PRICE_NS = 17.7         # ns actually used for stmt -> time (sensitivity knob)
FLOPS_STMT = 2 * LANES  # 128 flop per GEMM statement
FLOOR_US = 5.8          # launch floor, measured 5.5~6.0
CUBE_TFLOPS = 73.7      # A2 fp32 reference peak, NOT measured on this problem

# scheme A calibration
STURM_NS_PER_ROW = 82.0                 # measured: 17 sweeps x n rows x 82 ns
KROW = STURM_NS_PER_ROW / NS_STMT       # 4.633 dependent-priced statements / row
R_NOW = 17                              # kSturmRound=16 + 1 probe (shipped)
R_CHEEVJ = 24                           # official cheevj value (given)
KSTURM_MIN_N = 49                       # source: kSturmMinN, n<49 -> QL
QL_US = 15.5                            # measured: implicit QL block, n=16
INVIT_US = 3.0                          # measured: inverse-iteration chain, n=16

# scheme B defaults
SMLSIZ = 25                             # ilaenv ISPEC=9
ALPHA = 0.95                            # deflation ratio (n=256 measured 0.965/0.844)
ITERS = 4.46                            # DLAED4 mean iterations, random family
SYNC_US = 0.5                           # per cross-core barrier (UNVERIFIED)

# measured time buckets (us) -- used only for the end-to-end projections in S6
MEAS = {
    # n: (tbest, ours1, ours2)
    16: (30.90, 52.85, 53.99),
    15: (29.86, 49.94, 49.42),
    50: (108.88, 155.27, 155.39),
    64: (147.80, 188.31, 201.61),
}
LAM_MEAS = {15: 18.5, 16: 18.5, 50: 69.7, 64: 89.1}   # A-phase lambda, us (QL+invit / Sturm)
LAM_MEAS_RAW = {50: 68.6, 64: 93.7}                   # measured lambda only, us


# ----------------------------------------------------------------------------
# scheme A
# ----------------------------------------------------------------------------
def model_a(n, s=1, R=R_NOW, krow=KROW, floor=FLOOR_US,
            ql_us=QL_US, invit_us=INVIT_US):
    """Sturm / QL serial chain.  W == CP: every statement is on the chain."""
    if n < KSTURM_MIN_N:
        lam = ql_us + invit_us
        return dict(scheme="A", path="QL(scalar)+invit", n=n, s=s, R=None,
                    CP=float("nan"), W=float("nan"),
                    T_serial=lam, T_work=float("nan"), lam=lam,
                    T=lam + floor, floor=floor, chain_stmts=float("nan"))
    chain = R * n * krow
    lam_serial = chain * PRICE_NS / 1000.0
    lam_work = chain * PRICE_NS / 1000.0 / s      # NOT attainable: see report S2.2
    lam = max(lam_serial, lam_work)
    return dict(scheme="A", path="Sturm", n=n, s=s, R=R,
                CP=chain, W=chain, T_serial=lam_serial, T_work=lam_work,
                lam=lam, T=lam + floor, floor=floor, chain_stmts=chain)


# ----------------------------------------------------------------------------
# scheme B
# ----------------------------------------------------------------------------
def build_levels(n, smlsiz=SMLSIZ):
    """dlaed0.f:165-168 split rule: keep halving while the SHORTEST subproblem
    is still > SMLSIZ.  levels[0] = [n]; levels[-1] = bottom blocks."""
    levels = [[n]]
    cur = [n]
    while cur[-1] > smlsiz:
        nxt = []
        for b in cur:
            nxt.append(b // 2)          # IWORK(2J-1) = IWORK(J)/2
            nxt.append((b + 1) // 2)    # IWORK(2J)   = (IWORK(J)+1)/2
        cur = nxt
        levels.append(cur)
    return levels


def merge_cost(N, alpha=ALPHA, iters=ITERS):
    """One DLAED2+DLAED3 merge of size N (K = alpha*N surviving eigenvalues)."""
    K = alpha * N
    flop = alpha * alpha * N ** 3                 # identity when c2 = 0
    st_gemm = flop / FLOPS_STMT
    st_dur = 3.0 * iters * K * K / LANES          # 3 passes per iteration
    st_w = 2.0 * K * K / LANES                    # W update + normalisation
    st_scan = 6.0 * N / LANES                     # deflate crit1+crit2+rot+compact
    st_move = N * N / LANES                       # column move / DLACPY / S build
    cp = N / LANES + 3.0 * iters + 3.0 * K / LANES
    return dict(N=N, K=K, flop=flop, st_gemm=st_gemm, st_dur=st_dur, st_w=st_w,
                st_scan=st_scan, st_move=st_move,
                work=st_gemm + st_dur + st_w + st_scan + st_move, cp=cp)


def bottom_vec_cost(m):
    """Vectorised dsteqr on an m x m block: 2m sequential rotations, 1 statement
    each, + the 2m^3 accumulate GEMM.  This implementation does NOT exist yet."""
    st = 2.0 * m + 2.0 * m ** 3 / FLOPS_STMT
    return dict(m=m, work=st, cp=2.0 * m, us=st * PRICE_NS / 1000.0)


def bottom_scalar_us(m, ql_us=QL_US):
    """The QL that ships today: measured 15.5 us at m=16, chain length ~ m, plus
    4m statements to carry the eigenvectors (withZ=true).  [measured + model]"""
    return ql_us * (m / 16.0) + 4.0 * m * PRICE_NS / 1000.0


def lpt_makespan(jobs, s):
    """LPT scheduling of `jobs` (durations) onto s identical cores.

    A parallel stage with more blocks than cores must round: max(jobs) is only
    valid when len(jobs) <= s.  Longest-processing-time-first is within 4/3 of
    optimal, which is far tighter than any other assumption in this model.
    """
    if not jobs:
        return 0.0
    loads = [0.0] * max(1, int(s))
    for d in sorted(jobs, reverse=True):
        i = loads.index(min(loads))
        loads[i] += d
    return max(loads)


def model_b(n, s=1, smlsiz=SMLSIZ, alpha=ALPHA, iters=ITERS, gemm="aiv",
            bottom="scalar", sync_us=SYNC_US, floor=FLOOR_US):
    levels = build_levels(n, smlsiz)
    blocks = levels[-1]
    nlev = len(levels) - 1

    if bottom == "vec":
        bt = [bottom_vec_cost(m) for m in blocks]
        t_bottom = lpt_makespan([b["us"] for b in bt], s)
        w_bottom = sum(b["work"] for b in bt)
        cp_bottom = max(b["cp"] for b in bt)
    else:
        t_bottom = lpt_makespan([bottom_scalar_us(m) for m in blocks], s)
        w_bottom = float("nan")
        cp_bottom = float("nan")

    w_m = 0.0
    cp_m = 0.0
    flop = 0.0
    detail = []
    for k in range(nlev, 0, -1):          # executed bottom-up
        sizes = levels[k - 1]
        cps, ws, fl = [], 0.0, 0.0
        for N in sizes:
            mc = merge_cost(N, alpha, iters)
            cps.append(mc["cp"])
            ws += mc["work"]
            fl += mc["flop"]
            if gemm == "cube":
                ws -= mc["st_gemm"]       # GEMM leaves the AIV statement count
        w_m += ws
        cp_m += max(cps)
        flop += fl
        detail.append(dict(level=k, count=len(sizes), N=sizes[0], work=ws,
                           cp=max(cps), flop=fl))

    t_merge_serial = cp_m * PRICE_NS / 1000.0
    t_merge_work = w_m * PRICE_NS / 1000.0 / s
    t_merge = max(t_merge_serial, t_merge_work)
    t_cube = flop / (CUBE_TFLOPS * 1e12) * 1e6 if gemm == "cube" else 0.0
    t_merge = max(t_merge, t_cube)
    nbar = nlev + 1
    lam = t_bottom + t_merge + nbar * sync_us
    return dict(scheme="B", path="D&C", n=n, s=s, smlsiz=smlsiz, alpha=alpha,
                iters=iters, gemm=gemm, bottom=bottom,
                levels=[len(x) for x in levels], blocks=blocks,
                CP=cp_m, W=(w_bottom + w_m) if bottom == "vec" else w_m,
                cp_stmts=cp_m, cp_total=cp_m + cp_bottom if cp_bottom == cp_bottom else cp_m,
                work_stmts=w_m, w_bottom=w_bottom,
                t_bottom=t_bottom, t_merge_serial=t_merge_serial,
                t_serial_full=t_bottom + t_merge_serial,
                t_work_full=(w_m + w_bottom) * PRICE_NS / 1000.0 / s
                if bottom == "vec" else float("nan"),
                t_merge_work=t_merge_work, t_cube=t_cube, t_merge=t_merge,
                nbar=nbar, barriers_us=nbar * sync_us,
                flop=flop, lam=lam, T=lam + floor, floor=floor, detail=detail)


def model(n, scheme, s=1, **kw):
    if scheme.upper() == "A":
        return model_a(n, s=s, **{k: v for k, v in kw.items()
                                  if k in ("R", "krow", "floor", "ql_us", "invit_us")})
    return model_b(n, s=s, **{k: v for k, v in kw.items()
                              if k in ("smlsiz", "alpha", "iters", "gemm",
                                       "bottom", "sync_us", "floor")})


# ----------------------------------------------------------------------------
# printing
# ----------------------------------------------------------------------------
def one_line(r):
    if r["scheme"] == "A":
        return ("n=%-3d scheme=A path=%-18s s=%-2d R=%-3s | CP=%.0f W=%.0f stmt | "
                "T_serial=%7.2fus T_work=%7.2fus T=%7.2fus (lam=%6.2f floor=%.2f)"
                % (r["n"], r["path"], r["s"], r["R"] if r["R"] else "-",
                   r["CP"] if r["CP"] == r["CP"] else -1,
                   r["W"] if r["W"] == r["W"] else -1,
                   r["T_serial"], r["T_work"] if r["T_work"] == r["T_work"] else -1,
                   r["T"], r["lam"], r["floor"]))
    return ("n=%-3d scheme=B path=D&C smlsiz=%-3d alpha=%.2f iters=%.2f gemm=%-4s bottom=%-6s s=%-2d | "
            "CP=%.0f W=%.0f stmt | T_serial=%7.2fus T_work=%7.2fus T=%7.2fus "
            "(bottom=%.2f merge=%.2f bar=%.2f lam=%.2f floor=%.1f)"
            % (r["n"], r["smlsiz"], r["alpha"], r["iters"], r["gemm"], r["bottom"],
               r["s"], r["cp_total"], r["work_stmts"],
               r["t_serial_full"], r["t_work_full"], r["T"],
               r["t_bottom"], r["t_merge"], r["barriers_us"], r["lam"], r["floor"]))


def hr(title):
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)


def table_q1():
    """Q1: s grid for both schemes, all four n."""
    sgrid = [1, 2, 4, 5, 8, 10, 20, 40]
    for n in (15, 16, 50, 64):
        hr("Q1  n=%d   (A: R=%d, %.2f stmt/row = 82ns/row ; B: SMLSIZ=25 alpha=0.95 iters=4.46, "
           "bottom=scalar, gemm=aiv)" % (n, R_NOW, KROW))
        print("%-4s | %-42s | %-52s" % ("s", "A  T_serial  T_work   T", "B  T_serial  T_work   T   (bottom/merge/bar)"))
        print("-" * 118)
        for s in sgrid:
            a = model(n, "A", s=s, R=R_NOW)
            b = model(n, "B", s=s)
            print("%-4d | %8.2f %8.2f %8.2f %-12s | %8.2f %8.2f %8.2f  (%5.2f/%5.2f/%4.2f)"
                  % (s, a["T_serial"], a["T_work"] if a["T_work"] == a["T_work"] else -1,
                     a["T"], "", b["t_merge_serial"], b["t_merge_work"], b["T"],
                     b["t_bottom"], b["t_merge"], b["barriers_us"]))


def table_q2():
    """Q2: per-n A vs B, R in {15,17,24}, s in {1,2,3,4,10}, gemm aiv/cube."""
    for n in (15, 16, 50, 64):
        hr("Q2  n=%d   lambda phase only (us, floor 5.8 included)" % n)
        for R in (15, R_NOW, R_CHEEVJ):
            a = model(n, "A", s=1, R=R)
            print("  A  R=%-2d  krow=4.63 -> T=%7.2f us   (lam %6.2f)   "
                  "[ideal krow=1 -> %7.2f us, krow=2 -> %7.2f us]"
                  % (R, a["T"], a["lam"],
                     model(n, "A", s=1, R=R, krow=1.0)["T"],
                     model(n, "A", s=1, R=R, krow=2.0)["T"]))
        print("  " + "-" * 100)
        for gemm in ("aiv", "cube"):
            for bottom in ("scalar", "vec"):
                row = []
                for s in (1, 2, 3, 4, 5, 8, 10):
                    r = model(n, "B", s=s, gemm=gemm, bottom=bottom)
                    row.append("%6.2f" % r["T"])
                print("  B  gemm=%-4s bottom=%-6s  s=1..10: %s" % (gemm, bottom, " ".join(row)))
        print("  " + "-" * 100)
        b = model(n, "B", s=1)
        print("  B detail (s=1, gemm=aiv, bottom=scalar): levels=%s blocks=%s  "
              "W=%.0f CP=%.0f stmts  t_bottom=%.2f t_merge=%.2f"
              % (b["levels"], b["blocks"], b["work_stmts"], b["cp_stmts"],
                 b["t_bottom"], b["t_merge"]))


def table_q4():
    """Q4: what s buys when lambda is fixed (scheme A) and the D&C limit."""
    hr("Q4  upper bound of parallel speed-up, n=50/64  (total = non-lambda(measured) + lambda(model))")
    for n in (50, 64):
        tb, o1, o2 = MEAS[n]
        lam = LAM_MEAS[n]
        nonlam = o1 - lam
        print("\n  n=%d: tbest=%.2f  ours=%.2f  lambda(A,R=17)=%.2f  non-lambda=%.2f (floor included)"
              % (n, tb, o1, lam, nonlam))
        for s in (1, 2, 4, 8, 40):
            print("    A  s=%-2d  T_total = %.2f + %.2f = %8.2f us   (lambda unchanged)"
                  % (s, nonlam, lam, nonlam + lam))
        print("    A  s=inf  T_total = %.2f + %.2f = %8.2f us" % (FLOOR_US, lam, FLOOR_US + lam))
        # hypothetical: if the non-lambda bucket could be divided (it cannot, see S4)
        for s in (1, 2, 4, 8, 40, 10 ** 9):
            hyp = max(FLOOR_US, nonlam / s if s < 10 ** 9 else 0.0) + lam
            print("    (hypothetical, max(floor, non-lambda/s))  s=%-10s -> %8.2f us" %
                  ("inf" if s >= 10 ** 9 else s, hyp))
        for bottom in ("scalar", "vec"):
            print("    B  bottom=%-6s (D&C replaces lambda+invit):" % bottom)
            for s in (1, 2, 3, 4, 5, 8, 10, 13):
                b = model(n, "B", s=s, bottom=bottom)
                t = nonlam + b["lam"]
                print("       s=%-2d  T_total = %.2f + %.2f = %8.2f us   %s"
                      % (s, nonlam, b["lam"], t, "<= tbest" if t <= tb else ""))
        # s needed to reach tbest (bisect on integer s)
        for bottom in ("scalar", "vec"):
            need = None
            for s in range(1, 41):
                if nonlam + model(n, "B", s=s, bottom=bottom)["lam"] <= tb:
                    need = s
                    break
            print("    => to reach tbest %.2f: bottom=%-6s needs s=%s"
                  % (tb, bottom, need if need else ">40 (impossible)"))


# ----------------------------------------------------------------------------
# score
# ----------------------------------------------------------------------------
L15 = math.log(1.5)
CELLS = [  # (label, n, tbest, ours)
    ("n=16 #1", 16, 30.90, 52.85), ("n=16 #2", 16, 31.10, 53.99),
    ("n=15 #1", 15, 29.86, 49.94), ("n=15 #2", 15, 29.87, 49.42),
    ("n=50 #1", 50, 108.88, 155.27), ("n=50 #2", 50, 108.59, 155.39),
    ("n=64 #1", 64, 147.80, 188.31), ("n=64 #2", 64, 143.82, 201.61),
    ("n=200 #1", 200, 782.32, 12147.22), ("n=200 #2", 200, 782.80, 13113.16),
    ("n=256 #1", 256, 1047.28, 193044.64), ("n=256 #2", 256, 1049.13, 190048.00),
]


def cell_score(t, tbest):
    r = min(1.0, tbest / t)
    return 100.0 / (1.0 + math.log(1.0 / r) / L15)


def total_score(times):
    return sum(cell_score(times[i], CELLS[i][2]) for i in range(12)) / 12.0


def table_score():
    base = total_score([c[3] for c in CELLS])
    hr("S6  score scenarios  (score = mean_12[100/(1+ln(t/tbest)/ln1.5)], baseline %.4f, "
       "promotion line %.4f)" % (base, base + 8.0569))

    def scen(name, per_n):
        """per_n: dict n -> (t1, t2) or None"""
        times = []
        for lab, n, tb, ours in CELLS:
            times.append(per_n.get(n, (ours, ours))[0] if lab.endswith("#1") else
                         per_n.get(n, (ours, ours))[1])
        sc = total_score(times)
        print("  %-58s score=%8.4f  (%+7.4f)  %s" %
              (name, sc, sc - base, "PASS #3" if sc > base + 8.0569 else ""))
        return sc

    base_times = {n: (MEAS[n][1], MEAS[n][2]) for n in MEAS}

    # S1: W1 (segment-0 input DMA merged into one DataCopyPad) -- from SMALLN_AUDIT S3
    w1 = {16: (52.85 - 4.5, 53.99 - 4.5), 15: (49.94 - 4.2, 49.42 - 4.2),
          50: (155.27 - 14.0, 155.39 - 14.0), 64: (188.31 - 17.9, 201.61 - 17.9)}

    # S2/S3: D&C for n=50/64 (scalar bottom = today's QL, vec bottom = model)
    def dc(n, s, bottom, gemm="aiv"):
        nonlam = MEAS[n][1] - LAM_MEAS[n]
        lam = model(n, "B", s=s, bottom=bottom, gemm=gemm)["lam"]
        t1 = nonlam + lam
        nonlam2 = MEAS[n][2] - LAM_MEAS[n]
        return (t1, nonlam2 + lam)

    for bottom in ("scalar", "vec"):
        for s in (2, 3, 4, 8):
            d = {50: dc(50, min(s, 13), bottom), 64: dc(64, min(s, 10), bottom)}
            scen("D&C n=50/64  s=%d bottom=%s (aiv)" % (s, bottom),
                 {**base_times, **d})
    d = {50: dc(50, 3, "scalar"), 64: dc(64, 4, "scalar")}
    scen("W1 + D&C n=50/64 s=3/4 bottom=scalar", {**w1, **d})
    d = {50: dc(50, 3, "vec"), 64: dc(64, 4, "vec")}
    scen("W1 + D&C n=50/64 s=3/4 bottom=vec", {**w1, **d})

    # S5: n=15/16 lambda phase replaced (SMLSIZ=8 D&C, vec bottom) -- model only
    for n in (15, 16):
        b = model(n, "B", s=1, smlsiz=8, bottom="vec")
        print("    [n=%d SMLSIZ=8 D&C: lambda=%.2f us vs shipped QL+invit %.1f us]"
              % (n, b["lam"], QL_US + INVIT_US))
        t1 = MEAS[n][1] - LAM_MEAS[n] + b["lam"]
        t2 = MEAS[n][2] - LAM_MEAS[n] + b["lam"]
        scen("n=%d lambda -> SMLSIZ=8 D&C (vec bottom, model)" % n,
             {**base_times, **{n: (t1, t2)}})


def table_price():
    """Sensitivity to the per-statement price (the model's weakest assumption).

    Scheme A is pinned by measurement (82 ns/row), so it does NOT move with the
    price; only the statement-count-based scheme B does.
    """
    global PRICE_NS, KROW
    hr("S5b  sensitivity: stmt price 17.7 / 23.0 / 63.7 ns  (B only; A is pinned at 82ns/row)")
    print("  price(ns) | B(50,m=17,s=4) B(50,m=17,vec) | B(64,m=25,s=4) B(64,m=25,vec) | "
          "B(16,m=4,s=5) B(15,m=4,s=5)")
    saved = PRICE_NS
    for p in (17.7, 23.0, 63.7):
        PRICE_NS = p
        b50s = model(50, "B", s=4, smlsiz=17, bottom="scalar")["T"]
        b50v = model(50, "B", s=4, smlsiz=17, bottom="vec")["T"]
        b64s = model(64, "B", s=4, bottom="scalar")["T"]
        b64v = model(64, "B", s=4, bottom="vec")["T"]
        b16 = model(16, "B", s=5, smlsiz=4, bottom="scalar")["T"]
        b15 = model(15, "B", s=5, smlsiz=4, bottom="scalar")["T"]
        print("  %8.1f  | %14.2f %14.2f | %14.2f %14.2f | %12.2f %12.2f"
              % (p, b50s, b50v, b64s, b64v, b16, b15))
    PRICE_NS = saved
    KROW = STURM_NS_PER_ROW / saved
    print("  (A is unchanged at T=75.50 / 95.02 us for n=50 / n=64, R=17: 82 ns/row is measured)")


# ----------------------------------------------------------------------------
# self test
# ----------------------------------------------------------------------------
def selftest():
    ok = True
    a50 = model(50, "A", R=17)["lam"]
    a64 = model(64, "A", R=17)["lam"]
    print("[1] A(50,R=17)=%.2f us  (anchor 69.7)  %s" % (a50, "OK" if abs(a50 - 69.7) < 0.3 else "FAIL"))
    print("[2] A(64,R=17)=%.2f us  (anchor 89.1)  %s" % (a64, "OK" if abs(a64 - 89.1) < 0.3 else "FAIL"))
    ok &= abs(a50 - 69.7) < 0.3 and abs(a64 - 89.1) < 0.3
    b = model(256, "B", s=40, alpha=0.965, bottom="vec")
    print("[3] B(256,s=40,alpha=.965) W=%.0f stmt (anchor 1.93e5)  %s"
          % (b["W"], "OK" if abs(b["W"] - 1.93e5) / 1.93e5 < 0.05 else "FAIL"))
    ok &= abs(b["W"] - 1.93e5) / 1.93e5 < 0.05
    b = model(64, "B", s=1, bottom="vec")
    print("[4] B(64,s=1) W=%.0f stmt CP=%.0f levels=%s blocks=%s" %
          (b["W"], b["CP"], b["levels"], b["blocks"]))
    print("[5] tree check: 64/25 -> %s (expect 4 x 16, 2 merge levels)"
          % build_levels(64, 25))
    print("    50/25 -> %s ; 16/25 -> %s ; 15/25 -> %s"
          % (build_levels(50, 25), build_levels(16, 25), build_levels(15, 25)))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="eigh lambda-phase cost model (A: Sturm, B: D&C)")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--scheme", default="both", choices=["A", "B", "both", "a", "b"])
    ap.add_argument("--s", type=int, default=1, help="AIV cores inside ONE matrix")
    ap.add_argument("--R", type=int, default=R_NOW, help="Sturm sweeps (17 = shipped)")
    ap.add_argument("--krow", type=float, default=None,
                    help="dependent statements per Sturm row "
                         "(default 82ns/price, 1 = ideal)")
    ap.add_argument("--price-ns", type=float, default=NS_STMT,
                    help="ns per dependent vector statement (default 17.7)")
    ap.add_argument("--smlsiz", type=int, default=SMLSIZ)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--iters", type=float, default=ITERS)
    ap.add_argument("--gemm", default="aiv", choices=["aiv", "cube"])
    ap.add_argument("--bottom", default="scalar", choices=["scalar", "vec"])
    ap.add_argument("--sync-us", type=float, default=SYNC_US)
    ap.add_argument("--floor-us", type=float, default=FLOOR_US)
    ap.add_argument("--table", default="none",
                    choices=["none", "q1", "q2", "q4", "price", "score", "all"])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()

    global PRICE_NS, KROW
    PRICE_NS = a.price_ns
    KROW = STURM_NS_PER_ROW / PRICE_NS      # keep the 82 ns/row anchor
    krow = a.krow if a.krow is not None else KROW

    kw = dict(smlsiz=a.smlsiz, alpha=a.alpha, iters=a.iters, gemm=a.gemm,
              bottom=a.bottom, sync_us=a.sync_us, floor=a.floor_us,
              R=a.R, krow=krow)

    if a.table == "q1":
        table_q1(); return 0
    if a.table == "q2":
        table_q2(); return 0
    if a.table == "q4":
        table_q4(); return 0
    if a.table == "score":
        table_score(); return 0
    if a.table == "price":
        table_price(); return 0
    if a.table == "all":
        table_q1(); table_q2(); table_q4(); table_price(); table_score(); return 0

    out = []
    if a.scheme in ("A", "a", "both"):
        out.append(model(a.n, "A", s=a.s, **kw))
    if a.scheme in ("B", "b", "both"):
        out.append(model(a.n, "B", s=a.s, **kw))
    for r in out:
        print(one_line(r))
    if a.json:
        print(json.dumps([{k: v for k, v in r.items() if k != "detail"} for r in out],
                         ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
