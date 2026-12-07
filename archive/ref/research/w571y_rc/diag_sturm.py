#!/usr/bin/env python3
"""Instrumented copy of the Sturm bisection so hostsim can tell us WHICH of the
two mechanisms fires: (a) mid-point quantisation error, or (b) `return false`
(monotonicity/lo<hi) sending the caller into the fallback path.

Never writes outside ref\\research\\w571y_rc\\gen\\.
"""
from pathlib import Path
import numpy as np
import rc

SRC = rc.K["R13"]
GEN = rc.HERE / "gen"


def build_diag(kround):
    txt = SRC.read_text(encoding="utf-8")
    txt = txt.replace("constexpr int64_t kSturmRound = 13;",
                      "constexpr int64_t kSturmRound = %d;" % kround)
    i = txt.index("__aicore__ inline bool M1DSturmMultiSec")
    j = txt.index("__aicore__ inline void M1DALineSolve")
    body = txt[i:j]

    # 0) hoist the debug flag to the top of the body
    body = body.replace(
        "    float cs[64], e2[64], P[64];",
        "    const bool rcdbg = (std::getenv(\"RC_DBG\") != nullptr);\n"
        "    float cs[64], e2[64], P[64];", 1)

    # 1) print geometry once
    body = body.replace(
        "const float stepW = wG / static_cast<float>(n);",
        "const float stepW = wG / static_cast<float>(n);\n"
        "    if (rcdbg) std::fprintf(stderr, \"[RC] n=%lld R=%lld loG=%.9g hiG=%.9g wG=%.9g stepW=%.9g q=%.9g\\n\","
        " (long long)n, (long long)kSturmRound, (double)loG, (double)hiG, (double)wG, (double)stepW,"
        " (double)(stepW * std::pow(2.0f, -(float)kSturmRound) * 0.5f));", 1)

    # 2) tag every return false inside the body
    parts = body.split("return false;")
    assert len(parts) == 6, len(parts)
    body = parts[0]
    for idx, seg in enumerate(parts[1:]):
        body += ('{ if (rcdbg) std::fprintf(stderr, "[RC] return-false #%d\\n"); return false; }' % idx) + seg

    # 3) dump lam on success
    body = body.replace(
        "    return true;\n}",
        "    if (rcdbg) { std::fprintf(stderr, \"[RC] OK lam:\");\n"
        "        for (int64_t q = 0; q < n; ++q) std::fprintf(stderr, \" %.7g\", (double)lam[q]);\n"
        "        std::fprintf(stderr, \"\\n[RC] mingap: %.6g\\n\", (double)0.0); }\n"
        "    return true;\n}", 1)

    txt = txt[:i] + body + txt[j:]

    # 4) 决策点：lamOk / kmax / fastIt（在 M1DALineSolve 里）
    txt = txt.replace(
        "        fastIt = lamOk && (kmax <= kInvitMaxClus);",
        "        fastIt = lamOk && (kmax <= kInvitMaxClus);\n"
        "        if (std::getenv(\"RC_DBG\")) std::fprintf(stderr,"
        " \"[RC] lamOk=%d kmax=%lld kInvitMaxClus=%lld fastIt=%d w=%.7g tol=%.7g\\n\","
        " (int)lamOk, (long long)kmax, (long long)kInvitMaxClus, (int)fastIt,"
        " (double)(lamS[n - 1] - lamS[0]),"
        " (double)(kInvitClusEps * (n > 1 ? (lamS[n - 1] - lamS[0]) : 1.0f)));", 1)
    d = GEN / ("diag%02d" % kround)
    d.mkdir(exist_ok=True)
    (d / "linalg_eigh.cpp").write_text(txt, encoding="utf-8")
    for h in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
        (d / h).write_text((SRC.parent / h).read_text(encoding="utf-8"), encoding="utf-8")
    return rc.build("diag%02d" % kround, kernel=d / "linalg_eigh.cpp", vardir=d)


if __name__ == "__main__":
    import sys
    for R in (13, 16):
        exe = build_diag(R)
        for g in (5e-5, 1e-4, 2e-4):
            A = rc.batch_of(64, 1, "clu2", 4242, g)
            import os
            os.environ["RC_DBG"] = "1"
            W, V, err = rc.run(exe, A, 0, 20, "d%d" % R)
            geo = [l for l in err.splitlines() if l.startswith("[RC] n=")]
            fails = [l for l in err.splitlines() if "return-false" in l]
            oks = [l for l in err.splitlines() if "OK lam" in l]
            wr, _ = rc.ref(A[0], 0)
            print("R=%d gap=%.0e  %s | fails=%d ok=%d | lamerr=%.3e"
                  % (R, g, geo[0] if geo else "?", len(fails), len(oks),
                     np.abs(W[0] - wr).max()), flush=True)
            if fails:
                print("     ", fails[:3])
