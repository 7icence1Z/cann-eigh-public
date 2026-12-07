#!/usr/bin/env python3
"""n>64 必须逐位不变：orig vs B 在 n=128/200/256 上比较 W/V 的 IEEE 位串。"""
import hs571y as H

e0 = H.build(H.HERE / "var_orig", 1)
e1 = H.build(H.HERE / "var_B", 0)
bad = 0
for n in (128, 200, 256):
    for fam in ("random", "laplacian", "cluster"):
        A = H.fam(fam, n, 4242 + n)
        o = {}
        for tag, e in (("orig", e0), ("B", e1)):
            _, W, V, err = H.run(e, A, uplo=0, stats=True)
            o[tag] = (W, V, H.est(err))
        sw, dw = H.bits_equal(o["orig"][0], o["B"][0])
        sv, dv = H.bits_equal(o["orig"][1], o["B"][1])
        same_est = o["orig"][2] == o["B"][2]
        print("n=%-4d %-10s W %s V %s est %s (%d/%d, vecOps %d/%d)"
              % (n, fam, "bit-same" if sw else "DIFF", "bit-same" if sv else "DIFF",
                 "same" if same_est else "DIFF",
                 o["orig"][2].get("est", 0), o["B"][2].get("est", 0),
                 o["orig"][2].get("vecOps", 0), o["B"][2].get("vecOps", 0)))
        if not (sw and sv and same_est):
            bad += 1
print("不一致格数 =", bad, "/9")
