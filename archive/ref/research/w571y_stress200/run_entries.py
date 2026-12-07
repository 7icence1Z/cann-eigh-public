#!/usr/bin/env python3
"""§6 用：① 入口普查（证明 M1DSmSolve 在现行 kernel 里是死代码）；
② n=1..16 全量对拍；③ 「早退分支读未装载 UB」的机械扫描。"""
import io
import json
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import s2lib as S
import hs571y as H

PROBE = Path(r"D:\cann2026\ref\research\w571y_stress200\var_probe")
SRC = H.HERE / "var_orig" / "linalg_eigh.cpp"


def one(a):
    e0, e1, n, fam, uplo = a
    A = S.fam_clusters(n, 500 + n, kmax=1, gap=0.0) if fam == "cluster" else H.fam(fam, n, 700 + n)
    try:
        _, W0, V0, _ = H.run(e0, A, uplo=uplo)
        _, W1, V1, err1 = H.run(e1, A, uplo=uplo)
        j = H.judge(A, uplo, W1, V1)
        oc = H.occ(j)
        prb = {}
        for l in err1.splitlines():
            if l.startswith("[PRB]"):
                for k, v in re.findall(r"(\w+)=(-?\d+)", l):
                    prb[k] = prb.get(k, 0) + int(v)
        same = (np.ascontiguousarray(W0, "<f4").tobytes() == np.ascontiguousarray(W1, "<f4").tobytes() and
                np.ascontiguousarray(V0, "<f4").tobytes() == np.ascontiguousarray(V1, "<f4").tobytes())
        return dict(n=n, fam=fam, uplo=uplo, same=same, fin=j["fin"],
                    o_orth=oc["orth"], o_lam=oc["lam"], o_recon=oc["recon"], prb=prb)
    except Exception:
        import traceback
        return dict(n=n, fam=fam, uplo=uplo, err=traceback.format_exc()[:300])


def census():
    e0 = str(H.build(H.HERE / "var_orig", 1))
    e1 = str(H.build(PROBE, 1))
    print("orig md5", H.md5f(SRC), " probe md5", H.md5f(PROBE / "linalg_eigh.cpp"))
    jobs = []
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 72, 100, 128, 200, 256):
        jobs.append((e0, e1, n, "random", 0))
        jobs.append((e0, e1, n, "random", 1))
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = list(ex.map(one, jobs, chunksize=2))
    (S.LOG / "probe_entry.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print()
    print("| n | same | smSolve | aLineSolve | nLE1 | GMgate | GMren | UBgate | N2split | occ② |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    bad = 0
    for r in out:
        if r.get("err"):
            print("| %d | ERR | | | | | | | | |" % r["n"]); bad += 1; continue
        p = r["prb"]
        bad += 0 if r["same"] else 1
        print("| %d | %s | %d | %d | %d | %d | %d | %d | %d | %.4g |" %
              (r["n"], "OK" if r["same"] else "DIFF", p.get("entry", 0), 0, p.get("nLE1_branch", 0),
               p.get("gate", 0), p.get("renorm", 0), 0, p.get("split", 0), r["o_orth"]))
    print("位不一致格 =", bad)
    return out


def scan():
    s = io.open(SRC, encoding="utf-8").read()
    lines = s.split("\n")
    # 找所有 __aicore__ inline 函数体的行区间
    funcs = []
    for i, l in enumerate(lines):
        if "__aicore__ inline" in l and "(" in l:
            name = re.search(r"(\w+)\s*\(", l[l.index("inline") + 6:])
            if not name:
                continue
            # 花括号配对
            b = s.find("{", s.index(l, 0) if False else 0)
            start = sum(len(x) + 1 for x in lines[:i])
            j = s.find(") {", start)
            if j < 0:
                continue
            k, depth = j + 2, 0
            while k < len(s):
                if s[k] == "{":
                    depth += 1
                elif s[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            funcs.append((name.group(1), start, k))
    rows = []
    for name, a, b in funcs:
        body = s[a:b]
        first_load = None
        for pat in ("DataCopyPad(", "DataCopy(", "Duplicate(", "InitGlobalMemory(", "InitConstValue("):
            p = body.find(pat)
            if p >= 0 and (first_load is None or p < first_load):
                first_load = p
        reads = [(m.start(), m.group(1)) for m in re.finditer(r"(\w+)\.GetValue\(", body)]
        if not reads:
            continue
        lim = first_load if first_load is not None else 0
        early = [x for x in reads if x[0] < lim]
        if early:
            lineno = body.count("\n", 0, early[0][0]) + 1 + s.count("\n", 0, a)
            rows.append((name, lineno, early[0][1], len(early), len(reads)))
    print()
    print("机械扫描：函数体内「读 .GetValue() 出现在第一次 DataCopyPad/Duplicate 之前」")
    print("| 函数 | 首个越前读的行 | 缓冲 | 越前读数 | 总读数 |")
    print("|---|---:|---|---:|---:|")
    for r in sorted(rows, key=lambda t: -t[3]):
        print("| `%s` | %d | `%s` | %d | %d |" % r)
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["scan"]:
        scan()
    else:
        census()

