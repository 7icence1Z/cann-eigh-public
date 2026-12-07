# -*- coding: utf-8 -*-
"""W571y_JACOBI_PAR :: Q2/Q3 cost model.  Pure arithmetic, no numpy needed.

Ruler (identical to the one used for B2 in W571y_SMALLN.md):
    t = T0 + 17.7e-3 * chain_stmts + 17.7e-3 * indep_stmts / ILP   [us]
    T0 = 6.0 us (kernel launch floor, measured in W571y_SMALLN 搂3)
    17.7 ns = one dependent vector statement (no SIMD register file: one
              UB read -> ALU -> UB write-back per statement, 64 floats)
Additive terms that B2 does NOT pay but parallel Jacobi must:
    + n_sync * L                    (L = one 40-core SyncAll, [0.5,5] us, centre 2.5)
    + gm_bytes / (cores * bw)       (per-round row exchange through GM/L2)

Everything about statement counts is bottom-up and printed so it can be audited.
"""
import math

NS = 17.7e-3          # us per statement
T0 = 6.0
ILP = 2.0             # centre of the measured/assumed range [1.6, 3.0]

# ---- per-rotation statement decomposition, n=64 (one row = 64 floats = 1 stmt)
PER_ROT = {
    "lean": {"params": 4, "A rows p,q": 2, "V rows p,q": 2, "2x2 fixup": 0},   # = 8, the number used in W571y_SMALLN 搂6.2
    "realistic": {"params": 6, "A rows p,q": 5, "V rows p,q": 5, "2x2 fixup": 3},
}

# ---- contest shapes (from the task statement) and B2 reference numbers
CASES = [
    # n, batch, B2 stmts, B2 us/cell, B2 cores/matrix, sweeps needed (f32, E1)
    dict(n=16, batch=1, b2_st=1900, b2_us=19.4, b2_cores=8, S=5),
    dict(n=15, batch=1, b2_st=1900, b2_us=19.4, b2_cores=8, S=5),
    dict(n=50, batch=3, b2_st=12231, b2_us=95.1, b2_cores=5, S=6),
    dict(n=64, batch=4, b2_st=20416, b2_us=137.5, b2_cores=8, S=7),
]

def totals(c, mode):
    n, S = c["n"], c["S"]
    rots = S * n * (n - 1) // 2                    # rotations over all sweeps
    st = rots * sum(PER_ROT[mode].values())
    rounds = S * (n - 1 if n % 2 == 0 else n)      # HARD: 1 rendezvous per matching
    return rots, st, rounds

def model(c, mode, cores, L, ilp=ILP, bw_gbps=20.0):
    """cores = cores actually usable for ONE matrix.  Because a barrier sits at
    every round boundary, the critical core does ceil((n/2)/cores) rotations per
    round -> the round-quantised count below, not total/cores."""
    n = c["n"]
    rots, st, rounds = totals(c, mode)
    spr = sum(PER_ROT[mode].values())
    per_round = n // 2
    critical = rounds * math.ceil(per_round / cores) * spr
    ideal = st / cores
    chain = 8.0
    t = T0 + NS * chain + NS * max(0.0, critical - chain) / ilp
    t += rounds * L
    return t, critical, rounds, st, ideal

def main():
    print("=" * 96)
    print("A. per-rotation statement count (n=64; n=50/n=16 rows fit one 64-lane stmt)")
    print("=" * 96)
    for m, d in PER_ROT.items():
        print("  %-10s %s  = %d stmts/rotation" % (m, d, sum(d.values())))

    print()
    print("=" * 96)
    print("B. totals: rotations, statements, HARD rendezvous count")
    print("=" * 96)
    print("  %-4s %-7s %-3s %-9s %-10s %-10s %-8s %s"
          % ("n", "batch", "S", "rotations", "stmt(lean)", "stmt(real)", "rounds", "rounds/sweep"))
    for c in CASES:
        rl, sl, rd = totals(c, "lean")
        _, sr, _ = totals(c, "realistic")
        print("  %-4d %-7d %-3d %-9d %-10d %-10d %-8d %d"
              % (c["n"], c["batch"], c["S"], rl, sl, sr, rd, c["n"] - 1 if c["n"] % 2 == 0 else c["n"]))

    print()
    print("=" * 96)
    print("C. 40 cores on ONE matrix vs the cores actually available (batch packing)")
    print("=" * 96)
    print("  %-4s %-7s %-16s %-14s %s" % ("n", "batch", "cores/matrix", "rot/round", "note"))
    for c in CASES:
        avail = max(1, min(40 // c["batch"], c["n"] // 2))
        print("  %-4d %-7d %-16d %-14d %s"
              % (c["n"], c["batch"], avail, c["n"] // 2,
                 "matching caps a round at n/2; core gets %d rot/round"
                 % max(1, round((c["n"] // 2) / avail, 2)) if avail >= 1 else ""))

    print()
    print("=" * 96)
    print("D. the table (lean = 8 stmts/rot, ILP=2).  GM row traffic NOT included -> see F2")
    print("=" * 96)
    hdr = "  %-4s %-8s %-8s %-6s " % ("n", "stmts", "stmt/core", "rounds") + \
          " ".join("%-9s" % ("L=%g" % L) for L in (0, 0.1, 0.5, 1, 2.5, 5))
    print(hdr)
    for c in CASES:
        avail = max(1, min(40 // c["batch"], c["n"] // 2))
        row = "  %-4d %-8d %-8.0f %-6d " % (c["n"], totals(c, "lean")[1],
                                            model(c, "lean", avail, 0.0)[1], totals(c, "lean")[2])
        for L in (0, 0.1, 0.5, 1, 2.5, 5):
            t, _, _, _, _ = model(c, "lean", avail, L)
            row += "%-9.1f " % t
        print(row)
        print("       B2 reference (zero barrier): %.1f us" % c["b2_us"])

    print()
    print("=" * 96)
    print("E. realistic per-rotation cost (19 stmts) -- same table")
    print("=" * 96)
    print(hdr)
    for c in CASES:
        avail = max(1, min(40 // c["batch"], c["n"] // 2))
        row = "  %-4d %-8d %-8.0f %-6d " % (c["n"], totals(c, "realistic")[1],
                                            model(c, "realistic", avail, 0.0)[1],
                                            totals(c, "realistic")[2])
        for L in (0, 0.1, 0.5, 1, 2.5, 5):
            t, _, _, _, _ = model(c, "realistic", avail, L)
            row += "%-9.1f " % t
        print(row)

    print()
    print("=" * 96)
    print("F. breakeven barrier cost: L at which Jacobi == B2")
    print("=" * 96)
    print("  %-4s %-10s %-14s %-14s %s" % ("n", "B2 us", "L*(lean)", "L*(realistic)", "verdict"))
    for c in CASES:
        avail = max(1, min(40 // c["batch"], c["n"] // 2))
        out = []
        for mode in ("lean", "realistic"):
            t0, _, rounds, _, _ = model(c, mode, avail, 0.0)
            out.append((c["b2_us"] - t0) / rounds)
        print("  %-4d %-10.1f %-14.3f %-14.3f %s"
              % (c["n"], c["b2_us"], out[0], out[1],
                 "needs L < %.2f us (engineering floor is 0.5 us)" % max(out)))

    print()
    print("=" * 96)
    print("F2. GM row-exchange traffic (A and V rewritten every round, read back once)")
    print("=" * 96)
    print("  %-4s %-6s %-10s %-12s %-14s %-16s %s"
          % ("n", "cores", "rounds", "KB/round", "MB per matrix", "us @20 GB/s/core", "us @100 GB/s/core"))
    for c in CASES:
        n = c["n"]; avail = max(1, min(40 // c["batch"], c["n"] // 2))
        rounds = totals(c, "lean")[2]
        rots_per_round = n // 2
        kb = rots_per_round * 2 * 2 * n * 4 / 1024.0      # rot x {p,q} x {A,V} x n floats
        mb = kb * rounds / 1024.0
        print("  %-4d %-6d %-10d %-12.1f %-14.2f %-16.1f %.1f"
              % (n, avail, rounds, kb, mb,
                 mb * 1024 / (avail * 20 * 1e6) * 1e6,
                 mb * 1024 / (avail * 100 * 1e6) * 1e6))
    print("  -> even at L=0 this is a second additive term of the same order as the")
    print("     barrier term; it is why 'L=0' is not reachable even in principle.")

    print()
    print("=" * 96)
    print("G. the user's premise vs reality: 40 cores on one n=64 matrix")
    print("=" * 96)
    c = CASES[3]
    for cores in (40, 32, 10, 8):
        for mode in ("lean",):
            t, pc, rd, st, _ = model(c, mode, cores, 0.0)
            print("  cores=%-3d %-6s stmt/core=%-7.0f t(L=0)=%-8.1f us  rounds=%d  t(L=2.5)=%.1f us"
                  % (cores, mode, pc, t, rd, t + rd * 2.5))
    print("  -> the 57 us in the brief = 129024/40*17.7ns; it ignores (a) batch=4 packing")
    print("     (10 cores/matrix, not 40), (b) the 441 rendezvous, (c) ILP/rounding.")

if __name__ == "__main__":
    main()


def block_model(n, b, cores, L, S_b=6, ilp=ILP):
    """Block Jacobi with uniform block size b (last block smaller).  Same ruler."""
    m = -(-n // b)                       # ceil
    pairs = m * (m - 1) // 2
    rounds_per_sw = (m - 1) if m % 2 == 0 else m
    rounds = S_b * rounds_per_sw
    c = 2.45 * (2 * b) ** 2              # stmts to eigh a 2b block on ONE core
    per_round = m // 2
    per_core = rounds * math.ceil(per_round / cores) * c
    t = T0 + NS * 8.0 + NS * max(0.0, per_core - 8.0) / ilp + rounds * L
    return t, pairs, rounds, per_core, c

def HB():
    print("=" * 96)
    print("H. block Jacobi, same ruler (S_b=6 block sweeps, inner eigh 2.45*(2b)^2 one core)")
    print("=" * 96)
    print("  %-4s %-4s %-4s %-8s %-7s %-9s %-9s %-9s %-9s %s"
          % ("n", "b", "m", "blk-pairs", "rounds", "stmts/core", "L=0", "L=0.5", "L=2.5", "vs B2@2.5"))
    ref = {16: 19.4, 50: 95.1, 64: 137.5}
    for n in (16, 50, 64):
        cores = max(1, min(40 // {16: 1, 50: 3, 64: 4}[n], n // 2))
        for b in (4, 8, 16):
            if b > n: continue
            t0, pairs, rounds, pc, c = block_model(n, b, cores, 0.0)
            t5, _, _, _, _ = block_model(n, b, cores, 0.5)
            t25, _, _, _, _ = block_model(n, b, cores, 2.5)
            print("  %-4d %-4d %-4d %-8d %-7d %-9.0f %-9.1f %-9.1f %-9.1f %.2fx"
                  % (n, b, -(-n // b), pairs, rounds, pc, t0, t5, t25, t25 / ref[n]))
    print()

if __name__ == "__main__":
    main(); HB()
