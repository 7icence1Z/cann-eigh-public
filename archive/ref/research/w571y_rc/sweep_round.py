#!/usr/bin/env python3
"""kSturmRound sweep + hunk-revert scan.

V1) kSturmRound = 10..20 on top of the R13 source  -> dose-response curve.
V2) 2^4 hunk scan: B1 -> R13 consists of 4 text hunks; revert any subset.
    Hunk4 (kSturmRound 16->13) is the only semantic one.
All generated sources are written under ref\\research\\w571y_rc\\gen\\ (the only
writable tree); work\\ is never touched.
"""
import itertools, re, sys
from pathlib import Path

import numpy as np
import rc

GEN = rc.HERE / "gen"
GEN.mkdir(exist_ok=True)
B1 = rc.K["B1"]; R13 = rc.K["R13"]
B1TXT = B1.read_text(encoding="utf-8")
R13TXT = R13.read_text(encoding="utf-8")


def clusterAll(n, seed, gap):
    """判题文档 W571y_STURM_ACCURACY.md §4.2 的 cluster 族：全谱成对，对内间距 = gap。"""
    rng = np.random.default_rng(seed)
    npair = n // 2
    centers = np.linspace(-1.0, 1.0, npair)
    d = np.empty(n)
    d[:2 * npair:2] = centers - gap / 2
    d[1:2 * npair:2] = centers + gap / 2
    if n % 2:
        d[n - 1] = 1.0 + 0.5
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


REF = {}


def make_round(r):
    d = GEN / ("r%02d" % r)
    d.mkdir(exist_ok=True)
    txt = R13TXT.replace("constexpr int64_t kSturmRound = 13;",
                         "constexpr int64_t kSturmRound = %d;" % r)
    assert "kSturmRound = %d;" % r in txt
    (d / "linalg_eigh.cpp").write_text(txt, encoding="utf-8")
    for h in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
        (d / h).write_text((R13.parent / h).read_text(encoding="utf-8"), encoding="utf-8")
    return d


def score(exe, A, uplo=0, blk=20, tag="x"):
    n = A.shape[-1]
    W, V, _ = rc.run(exe, A, uplo, blk, tag)
    badV = badL = 0
    percol = np.zeros(n, int)
    for j in range(A.shape[0]):
        wr, vr = rc.ref(A[j], uplo)
        okV, okW, _ = rc.elem_match(V[j], W[j], vr, wr)
        badV += int((~okV).sum()); badL += int((~okW).sum())
        percol += (~okV).sum(axis=0)
    return 1.0 - badV / (n * n * A.shape[0]), badV, badL, percol


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "rounds"
    n, batch = 64, 4
    if mode == "rounds":
        data = {}
        for g in (1e-4, 5e-5, 3e-5):
            data[g] = rc.batch_of(n, batch, "clu2", 4242, g)
        print("%-6s %-9s %-9s %-9s | %s" % ("R", "gap1e-4", "gap5e-5", "gap3e-5", "note"))
        for r in (10, 11, 12, 13, 14, 15, 16, 17, 20):
            d = make_round(r)
            exe = rc.build("r%02d" % r, kernel=d / "linalg_eigh.cpp", vardir=d)
            out = []
            for g in (1e-4, 5e-5, 3e-5):
                s = score(exe, data[g], 0, 20, "r%d" % r)
                out.append(s[1])
            print("%-6d %-9d %-9d %-9d | badV(R13 source, clu2 seed=4242)" % (r, out[0], out[1], out[2]),
                  flush=True)
    elif mode == "hunks":
        print("--- 2^4 hunk scan ---")
        import difflib
        a = B1TXT.splitlines(); b = R13TXT.splitlines()
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
        # group opcodes into the 4 unified-diff hunks (n=4 context): merge across
        # equal runs shorter than 40 lines, split across the big gaps (>70).
        groups = []
        for o in ops:
            if groups and o[1] - groups[-1][-1][2] <= 40:
                groups[-1].append(o)
            else:
                groups.append([o])
        print("hunk groups:", len(groups))
        for gi, g in enumerate(groups):
            for o in g:
                print("   hunk%d %s a[%d:%d] b[%d:%d]" % (gi, o[0], o[1], o[2], o[3], o[4]))
        e1 = rc.build("B1")
        A = np.stack([clusterAll(n, 200 + j, 2.5e-4) for j in range(batch)])
        REF["B1"] = rc.run(e1, A, 0, 20, "B1")[:2]
        for mask in itertools.product((0, 1), repeat=len(groups)):
            lines = []
            p = 0
            for gi, g in enumerate(groups):
                A0, A1 = g[0][1], g[-1][2]
                B0, B1 = g[0][3], g[-1][4]
                lines.extend(a[p:A0])
                lines.extend(b[B0:B1] if mask[gi] else a[A0:A1])
                p = A1
            lines.extend(a[p:])
            d = GEN / ("h%s" % "".join(str(x) for x in mask))
            d.mkdir(exist_ok=True)
            (d / "linalg_eigh.cpp").write_text("\n".join(lines) + "\n", encoding="utf-8")
            for h in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
                (d / h).write_text((R13.parent / h).read_text(encoding="utf-8"), encoding="utf-8")
            exe = rc.build(d.name, kernel=d / "linalg_eigh.cpp", vardir=d)
            A = np.stack([clusterAll(n, 200 + j, 2.5e-4) for j in range(batch)])
            W, V, _ = rc.run(exe, A, 0, 20, d.name)
            ref1 = REF["B1"]
            eq1 = (np.array_equal(W.view(np.uint32), ref1[0].view(np.uint32))
                   and np.array_equal(V.view(np.uint32), ref1[1].view(np.uint32)))
            s = score(exe, A, 0, 20, d.name)
            print("mask=%s badV=%-5d nCol=%-3d  bitwise==B1:%s"
                  % ("".join(str(x) for x in mask), s[1], int((s[3] > 0).sum()), eq1), flush=True)
