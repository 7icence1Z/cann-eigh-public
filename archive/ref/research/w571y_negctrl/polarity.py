# -*- coding: utf-8 -*-
"""w571y_negctrl / polarity.py —— `Select` 极性对照（报告 §2.5 / §6.2 的数据源）。

四个变体、两个族、两档 n、uplo=0、seed=12345（8 格/变体）：
  var_base   标量基线
  var_E2ok   E-2，判据 = Sm[R0]<=0，Select 回退值写在 src0 位（正确）
  var_E2inv  E-2，判据**同样正确**，但三条 Select 写成 Select(dst, mkZ, dst, fallback)
  var_E2n6   E-2，判据 = Lane[sXn]==0（N-6）

结论（本脚本要固定的事实）：`var_E2inv` 与 `var_E2n6` 产出**同一种**全 NaN ⇒
"看到 NaN"不能定因，判据错与极性反是两个独立缺陷。

输出：logs/select_polarity.json
用法：py -3 polarity.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nclib as N  # noqa: E402

VARIANTS = ["var_base", "var_E2ok", "var_E2inv", "var_E2n6"]
FAMS = ["diag", "tridiag"]
NS = (16, 64)
SEED = 12345
UPLO = 0


def main():
    rows = []
    for v in VARIANTS:
        exe, _log = N.build(HERE / v)
        for fam in FAMS:
            for n in NS:
                A = N.FAMS[fam](n, SEED)
                W, V, _err = N.run(exe, A, UPLO)
                W = np.asarray(W, "<f4").ravel()
                V = np.asarray(V)
                fin = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
                rows.append(dict(v=v, fam=fam, n=n, seed=SEED, uplo=UPLO,
                                 finite=fin,
                                 nan_W=int(np.isnan(W).sum()),
                                 nan_V=int(np.isnan(V).sum()),
                                 W_head=[float(x) for x in W[:4]]))
                print("%-11s %-8s n=%-3d finite=%d  nanW=%-3d  W[:4]=%s"
                      % (v, fam, n, int(fin), int(np.isnan(W).sum()), W[:4]))
    out = HERE / "logs" / "select_polarity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n_ok = sum(1 for r in rows if r["finite"])
    print("\n[小结] %d/%d 格有限；全灭的格：%s"
          % (n_ok, len(rows), sorted({r["v"] for r in rows if not r["finite"]})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
