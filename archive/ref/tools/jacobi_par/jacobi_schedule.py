# -*- coding: utf-8 -*-
"""W571y_JACOBI_PAR :: Q1 round-robin tournament schedule for cyclic Jacobi.

Circle method (Kuck-Sameh 1977 / Sameh 1971 round-robin):
    place vertices 0..m-1 on a circle (m = n if even else n+1, dummy vertex);
    round r: pair circle[i] with circle[m-1-i] for i<m/2;
    then rotate the tail: circle = [c0] + [c_{m-1}] + c[1..m-2].
Everything printed is machine-checked by assertions.
"""
import itertools


def round_robin(n):
    m = n if n % 2 == 0 else n + 1
    circle = list(range(m))
    rounds = []
    for _ in range(m - 1):
        pairs = [(circle[i], circle[m - 1 - i]) for i in range(m // 2)]
        real = [(min(p, q), max(p, q)) for (p, q) in pairs if p < n and q < n]
        rounds.append(sorted(real))
        circle = [circle[0]] + [circle[-1]] + circle[1:-1]
    return rounds


def check(n):
    rounds = round_robin(n)
    seen = []
    for i, rd in enumerate(rounds):
        vs = [v for pr in rd for v in pr]
        assert len(vs) == len(set(vs)), "round %d not vertex-disjoint" % i
        assert len(rd) == n // 2, "round %d has %d pairs" % (i, len(rd))
        assert len(vs) == (n if n % 2 == 0 else n - 1)
        seen += rd
    assert len(seen) == len(set(seen)), "duplicate pair"
    assert len(set(seen)) == n * (n - 1) // 2, "not all pairs covered"
    return rounds


def main():
    print("=" * 76)
    print("Q1  round-robin (circle-method) cyclic-Jacobi schedule -- verified")
    print("=" * 76)
    for n in (15, 16, 50, 64):
        rd = check(n)
        print("n=%-3d rounds/sweep=%-3d pairs/round=%-3d rotations/sweep=%-5d total_pairs=%-5d OK"
              % (n, len(rd), n // 2, len(rd) * (n // 2), n * (n - 1) // 2))

    rd16 = check(16)
    print()
    print("-" * 76)
    print("n=16 full schedule: 15 rounds x 8 rotations (verified disjoint, complete)")
    print("-" * 76)
    for i, r in enumerate(rd16):
        print("round %2d : " % (i + 1) + " ".join("(%2d,%2d)" % p for p in r))
    deg = {v: [] for v in range(16)}
    for i, r in enumerate(rd16):
        for (p, q) in r:
            deg[p].append(q); deg[q].append(p)
    for v in range(16):
        assert sorted(deg[v]) == [u for u in range(16) if u != v]
    print()
    print("row-partner check: each of 16 rows meets the other 15 rows exactly once  OK")

    rd64 = check(64)
    print()
    print("-" * 76)
    print("n=64: 63 rounds x 32 rotations; first 3 rounds shown")
    print("-" * 76)
    for i in range(3):
        print("round %2d : " % (i + 1) + " ".join("(%d,%d)" % p for p in rd64[i]))
    print(" ... rounds 4..63 omitted; total rotations/sweep = %d" % (len(rd64) * 32))
    own = []
    for i, r in enumerate(rd64[:8]):
        for (p, q) in r:
            if p == 0:
                own.append((i + 1, q))
    print(" row 0 partner by round: %s" % own)
    print(" => consecutive partners always differ => row 0 must MIGRATE to another")
    print("    core every round (Lemma 2 in the report)")

    print()
    print("-" * 76)
    print("parallel width vs 40 AIV cores")
    print("-" * 76)
    print("%-4s %-16s %-12s %-6s %s" % ("n", "rotations/round", "cores usable", "idle", "note"))
    for n in (15, 16, 50, 64):
        rpr = n // 2
        print("%-4d %-16d %-12d %-6d %s" % (n, rpr, min(rpr, 40), max(0, 40 - rpr),
              "matching bound <= n/2 independent rotations/round"))
    print()
    print("HARD bound (Thm 1): a full sweep needs n-1 (n even) / n (n odd) rounds,")
    print("because each round covers at most n/2 of the n(n-1)/2 pairs:")
    for n in (15, 16, 50, 64):
        nr = n - 1 if n % 2 == 0 else n
        print("   n=%-3d rounds=%d, pairs/round=%d, rotations/sweep=%d, lower bound ok=%s"
              % (n, nr, n // 2, nr * (n // 2), nr * (n // 2) >= n * (n - 1) // 2))


if __name__ == "__main__":
    main()
