# -*- coding: utf-8 -*-
"""负向对照：证明「V/W 位模式全等」这条 gate 有牙齿。

做法：把 var_pA 里的 `-0.5f` 换成相邻的 `-0.49999997f`（差 1 ulp），其余一字不改。
如果位对拍照样报「全等」，那说明 gate 是假的；必须报「不全等」才算 gate 有效。
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

import dvlib as D

HERE = D.HERE
SRC = HERE / "var_pA" / "linalg_eigh.cpp"
DST = HERE / "var_pA_bad"


def main():
    src = SRC.read_bytes()
    old = b"AscendC::Muls(Lane[sScr], Lane[sScr], -0.5f,     1u);"
    new = b"AscendC::Muls(Lane[sScr], Lane[sScr], -0.49999997f, 1u);"
    c = src.count(old)
    print("target hits =", c)
    if c != 1:
        return 1
    out = src.replace(old, new)
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "linalg_eigh.cpp").write_bytes(out)
    for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
        (DST / f).write_bytes((SRC.parent / f).read_bytes())
    print("var_pA_bad md5 =", hashlib.md5(out).hexdigest())

    exeA, _ = D.build(HERE / "var_pA")
    exeB, _ = D.build(DST)
    expA = ((SRC).as_posix(), D.md5f(SRC))
    expB = ((DST / "linalg_eigh.cpp").as_posix(), D.md5f(DST / "linalg_eigh.cpp"))

    for n in (15, 16, 50, 64):
        A = D.cluster_gap(n, 12345, gap=2.5e-4)
        _, WA, VA, _ = D.run(exeA, A, uplo=0, exp=expA)
        _, WB, VB, _ = D.run(exeB, A, uplo=0, exp=expB)
        sV, dV = D.HS.bits_equal(VA, VB)
        sW, dW = D.HS.bits_equal(WA, WB)
        nb = int(np.count_nonzero(
            np.ascontiguousarray(VA, dtype="<f4").view(np.uint32) !=
            np.ascontiguousarray(VB, dtype="<f4").view(np.uint32)))
        print("n=%-3d Vbits_equal=%-5s Wbits_equal=%-5s  V差异元素=%d/%d  maxdiffV=%g"
              % (n, sV, sW, nb, VA.size, dV))
    return 0


if __name__ == "__main__":
    sys.exit(main())
