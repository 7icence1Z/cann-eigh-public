#!/usr/bin/env python3
"""§3/§5 关键曲线：固定 n、gap，只改「塌缩簇里有多少列」s，看 ② 怎么涨。
这是把「簇大小 × n」钉成定量关系的实验。"""
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import s2lib as S
import hs571y as H

PROBE = Path(r"D:\cann2026\ref\research\w571y_stress200\var_probe")


def sizefam(n, s, gap, seed):
    """n 维谱：中间 s 个特征值以 gap 等距挤在一起，其余按 linspace 铺开；‖A‖₂≈1。"""
    rng = np.random.default_rng(seed)
    s = int(min(s, n))
    rest = n - s
    left = np.linspace(-1.0, -0.3, rest // 2 + 1)[:-1] if rest else np.zeros(0)
    right = np.linspace(0.3, 1.0, rest - left.size)
    d = np.concatenate([left, 0.0 + gap * np.arange(s), right])
    assert d.size == n, (d.size, n)
    d = np.sort(d)
    Q = H.rand_orth(n, rng)
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def one(a):
    e0, n, s, gap, sam = a
    try:
        A = sizefam(n, s, gap, 4000 + zlib.crc32(("%d|%d|%r|%d" % (n, s, gap, sam)).encode()) % 100000)
        _, W, V, err = H.run(e0, A, uplo=0)
        j = H.judge(A, 0, W, V)
        oc = H.occ(j)
        return dict(n=n, s=s, gap=gap, sam=sam, fin=j["fin"], o_orth=oc["orth"],
                    o_lam=oc["lam"], o_recon=oc["recon"], kmax_out=int(H.kmax_of(W)[0]))
    except Exception:
        import traceback
        return dict(n=n, s=s, gap=gap, sam=sam, err=traceback.format_exc()[:200])


def main():
    e0 = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"))
    jobs = []
    SS = [1, 2, 3, 4, 8, 16, 25, 50, 100, 128]
    for n in (64, 128, 200, 256):
        for s in SS:
            if s > n:
                continue
            for gap in (1e-4,):
                for k in range(5):
                    jobs.append((e0, n, s, gap, k))
    with ProcessPoolExecutor(max_workers=5) as ex:
        out = list(ex.map(one, jobs, chunksize=1))
    (S.LOG / "probe_size.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print()
    print("| n | 簇大小 s | gap | ②超限 | max occ② | med occ② | max occλ | kmax(输出) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in (64, 128, 200, 256):
        for s in SS:
            if s > n:
                continue
            sub = [r for r in out if not r.get("err") and r["n"] == n and r["s"] == s]
            if not sub:
                continue
            o = sorted(r["o_orth"] for r in sub)
            print("| %d | %d | 1e-04 | %d/%d | %.4g | %.4g | %.4g | %d |" %
                  (n, s, sum(1 for r in sub if r["o_orth"] > 1), len(sub), max(o),
                   o[len(o) // 2], max(r["o_lam"] for r in sub), sub[0]["kmax_out"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
