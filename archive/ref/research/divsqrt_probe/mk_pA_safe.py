# -*- coding: utf-8 -*-
"""var_pA_safe：阶段 A 的「消除真机 FMA 疑点」可选写法。

阶段 A 的 A-13 把 `Axpy(Sm[T3], Sm[tA+k*pad], cfS, np)` 改成
`MulAddDst(Sm[T3], Sm[tA+k*pad], Lane[sBC], np)`。替身里 MulAddDst 是「先乘后加、
两次舍入」，与 Axpy 逐位相同；但**真机是否把 MulAddDst 融合成单次舍入的 FMA 未验证**
（作者自己在 shim:576-578 写明了这条）。若真机融合，阶段 A 就**不是**零风险。

本变体把这一步换成 Mul + Add 两步（用 Lane[sY] 当 pad 长的临时区），
在任何融合策略下都与原 Axpy 逐位相同 ⇒ 把那唯一的未证明步也消掉。
代价：每步 +1 条矢量指令。
"""
import hashlib
import sys
from pathlib import Path

import dvlib as D

HERE = D.HERE
SRC = HERE / "var_pA" / "linalg_eigh.cpp"
DST = HERE / "var_pA_safe"

OLD = (b"        AscendC::Gather(Lane[sBC], Lane[sCfS], LaneU[sZT], 0u, np);\n"
       b"        AscendC::MulAddDst(Sm[T3], Sm[tA + k * pad], Lane[sBC], np);"
       b"  // \xe6\x9b\xbf\xe4\xbb\xa3 :4029 Axpy(...,cfS,np)\n")
NEW = (b"        AscendC::Gather(Lane[sBC], Lane[sCfS], LaneU[sZT], 0u, np);\n"
       b"        // [safe] Mul+Add in two steps: avoids a possible single-rounding FMA\n"
       b"        AscendC::Mul(Lane[sY], Sm[tA + k * pad], Lane[sBC], np);\n"
       b"        AscendC::Add(Sm[T3], Sm[T3], Lane[sY], np);\n")


def main():
    src = SRC.read_bytes()
    c = src.count(OLD)
    print("target hits =", c)
    if c != 1:
        # 退一步：只匹配 MulAddDst 那一行
        OLD2 = b"        AscendC::MulAddDst(Sm[T3], Sm[tA + k * pad], Lane[sBC], np);"
        c2 = src.count(OLD2)
        print("fallback hits =", c2)
        if c2 != 1:
            return 1
        out = src.replace(OLD2,
                          b"        AscendC::Mul(Lane[sY], Sm[tA + k * pad], Lane[sBC], np);\n"
                          b"        AscendC::Add(Sm[T3], Sm[T3], Lane[sY], np);")
    else:
        out = src.replace(OLD, NEW)
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "linalg_eigh.cpp").write_bytes(out)
    for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
        (DST / f).write_bytes((SRC.parent / f).read_bytes())
    print("var_pA_safe md5 =", hashlib.md5(out).hexdigest())

    exes = {}
    for v in ("var_base", "var_pA", "var_pA_safe"):
        vd = HERE / v
        exes[v] = (D.build(vd)[0],
                   ((vd / "linalg_eigh.cpp").as_posix(), D.md5f(vd / "linalg_eigh.cpp")))
    bad = 0
    for n in (15, 16, 50, 64):
        for uplo in (0, 1):
            for seed in (12345, 20261104):
                A = D.cluster_gap(n, seed, gap=2.5e-4)
                r = {}
                for v in exes:
                    _, W, V, err = D.run(exes[v][0], A, uplo=uplo, exp=exes[v][1])
                    sc = D.sync_count(err) or {}
                    r[v] = (W, V, (sc.get("V_S", 0) + sc.get("S_V", 0)) // 2)
                sV, _ = D.HS.bits_equal(r["var_base"][1], r["var_pA_safe"][1])
                sW, _ = D.HS.bits_equal(r["var_base"][0], r["var_pA_safe"][0])
                pr, _ = D.pr_sign(A, uplo, r["var_pA_safe"][1])
                ok = sV and sW
                bad += 0 if ok else 1
                print("n=%-3d uplo=%d seed=%-9d Vbit=%-5s Wbit=%-5s pairs=%d  pr=%.6f"
                      % (n, uplo, seed, sV, sW, r["var_pA_safe"][2], pr))
    print("pA_safe 位模式失配格数 =", bad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
