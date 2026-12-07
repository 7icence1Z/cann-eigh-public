#!/usr/bin/env python3
"""§5: 双簇定向压力 —— n x gap x 30 随机样本，比较 orig / A / B 的失效率。

720 格 = n{15,16,50,64} x gap{1e-3..1e-8} x 30 样本。
每格只跑一次（不计时），只看三条判据是否超限。

变体：orig(kSmallALine=true) / A(只改两处闸门 >=3 -> >=2) / B(kSmallALine=false)
      B+A 不单列：静态已证 A 的改动在 aLine=false 下是死代码，run_fixA.py 另有逐位实证。
"""
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import hs571y as H

VARIANTS = (("orig", 1), ("A", 1), ("B", 0))
NS = [15, 16, 50, 64]
GAPS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
SAMPLES = 30
LOG = H.HERE / "logs"
LOG.mkdir(exist_ok=True)


def one(args):
    exes, n, gap, s = args
    try:
        A = H.fam("clu2", n, 400000 + 1000 * NS.index(n) + 100 * GAPS.index(gap) + s, gap=gap)
        dref = np.linalg.eigvalsh(H.a_eff(A, 0))
        rec = dict(n=n, gap=gap, s=s, realgap=float(np.min(np.diff(dref))))
        for tag, _ in VARIANTS:
            Ao, W, V, err = H.run(exes[tag], A, uplo=0, stats=False)
            j = H.judge(A, 0, W, V)
            oc = H.occ(j)
            rec[tag] = dict(orth=j["orth"], o_orth=oc["orth"], o_lam=oc["lam"],
                            o_recon=oc["recon"], kmax=H.kmax_of(W)[0],
                            fail=(not j["fin"]) or oc["lam"] > 1 or oc["orth"] > 1 or oc["recon"] > 1,
                            fail2=oc["orth"] > 1)
        return rec
    except Exception:
        return dict(n=n, gap=gap, s=s, err=traceback.format_exc()[:500])


def main():
    exes = {t: str(H.build(H.HERE / ("var_" + t), a)) for t, a in VARIANTS}
    for t, e in exes.items():
        print("%-5s %s" % (t, H.md5f(H.HERE / ("var_" + t) / "linalg_eigh.cpp")))
    cells = [(exes, n, g, s) for n in NS for g in GAPS for s in range(SAMPLES)]
    out = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one, cells)):
            out.append(r)
            if r.get("err"):
                print("ERR", r["n"], r["gap"], r["s"], r["err"][:200])
            if (i + 1) % 60 == 0:
                print("... %d/%d" % (i + 1, len(cells)), flush=True)
    (LOG / "stress720.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    rows = []
    rows.append("| n | gap | 样本 | 实测最小间隙 | orig ②超 | orig 失败 | A ②超 | A 失败 | B ②超 | B 失败 | orig max occ② | A max occ② | B max occ② |")
    rows.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in NS:
        for g in GAPS:
            sub = [r for r in out if not r.get("err") and r["n"] == n and r["gap"] == g]
            if not sub:
                continue
            rg = float(np.min([r["realgap"] for r in sub]))
            def cnt(t, k):
                return sum(1 for r in sub if r[t][k])
            def mx(t):
                return max(r[t]["o_orth"] for r in sub)
            rows.append("| %d | %.0e | %d | %.2e | %d | %d | %d | %d | %d | %d | %.4g | %.4g | %.4g |"
                        % (n, g, len(sub), rg, cnt("orig", "fail2"), cnt("orig", "fail"),
                           cnt("A", "fail2"), cnt("A", "fail"),
                           cnt("B", "fail2"), cnt("B", "fail"), mx("orig"), mx("A"), mx("B")))
    txt = "\n".join(rows)
    (LOG / "stress720.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    tot = [r for r in out if not r.get("err")]
    for t, _ in VARIANTS:
        print("%-5s ②超限=%3d/%d  任判据失败=%3d/%d"
              % (t, sum(1 for r in tot if r[t]["fail2"]), len(tot),
                 sum(1 for r in tot if r[t]["fail"]), len(tot)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
