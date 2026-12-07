# -*- coding: utf-8 -*-
"""w86-g256 逐位一致性：n≤200 与 w77-safe-v2 的 λ 与 V 必须逐位相同（uint32 比较）。"""
import sys, os, tempfile, json
sys.path.insert(0, r"D:\cann2026\tools\hostsim_w82")
import numpy as np, judge, run as R
from pathlib import Path

TMP = Path(tempfile.gettempdir())
ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
W77 = ROOT / "w77-safe-v2"
W86 = ROOT / "w86-g256"
FAMS = ["random", "cluster", "tight", "laplacian", "scaled"]
NS = [50, 64, 100, 128, 200]
BS = [1, 2, 4]


def go(v, n, b, uplo, mf, tag):
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / f"id_out_{tag}.bin"
    ok, msg = R.build_and_run(v, n, b, uplo, 9, 0, out, blocks=min(b, 40))
    if not ok:
        raise SystemExit("run failed %s: %s" % (tag, msg[:500]))
    return R.load_out(out)


rows = []
bad_total = 0
for n in NS:
    for fam in FAMS:
        for uplo in (0, 1):
            A_in, A_eff = judge.make_A(n, fam, uplo, 12345)
            for b in BS:
                mats = np.repeat(A_in[None, :, :], b, axis=0).astype(np.float32)
                mf = TMP / "id_in.bin"
                mats.tofile(mf)
                tag = f"{n}_{fam}_{uplo}_{b}"
                n1, b1, A1, W1, V1 = go(W77, n, b, uplo, mf, "77_" + tag)
                n2, b2, A2, W2, V2 = go(W86, n, b, uplo, mf, "86_" + tag)
                dw = int((W1.view(np.uint32) != W2.view(np.uint32)).sum())
                dv = int((V1.view(np.uint32) != V2.view(np.uint32)).sum())
                bad_total += dw + dv
                rows.append(dict(n=n, fam=fam, uplo=uplo, b=b, dw=dw, dv=dv))
                if dw or dv:
                    print("DIFF n=%d %-9s U%d b=%d  dW=%d dV=%d" % (n, fam, uplo, b, dw, dv), flush=True)
print("\n=== 组合数 %d，λ 不同项合计 %d，V 不同项合计 %d ===" % (
    len(rows), sum(r["dw"] for r in rows), sum(r["dv"] for r in rows)))
print("逐位一致:", "是" if bad_total == 0 else "否")
json.dump(rows, open(TMP / "id86.json", "w"))
