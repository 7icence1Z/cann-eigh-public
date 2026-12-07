# -*- coding: utf-8 -*-
"""判据④基线：cluster(gap=2.5e-4) 族上 V·s 与 numpy 参考逐元素 isclose 命中率。
判据④ := isclose(V*s, V_ref, atol=1e-4, rtol=1e-4) 的命中率 = 1.000000。
只读 work\，只写 ref\research\w571y_n50n64\。"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shim"))
import judge as J  # noqa: E402
import run as R     # noqa: E402

VAR = HERE / "var" / "seg"
TMP = HERE / "out"
TMP.mkdir(exist_ok=True)


def one(n, batch, uplo, family="cluster", seed=12345, variant=None):
    A_in, A_eff = J.make_A(n, family, uplo, seed)
    mats = np.repeat(A_in[None, :, :], batch, axis=0).astype(np.float32)
    mf = TMP / "p4_in.bin"
    mats.tofile(mf)
    import os
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / "p4_out.bin"
    ok, msg = R.build_and_run(variant or VAR, n, batch, uplo, 9, 0, out,
                              blocks=min(batch, 40))
    if not ok:
        return None, msg
    n2, b, _A, W, V = R.load_out(out)
    W = W.reshape(b, n)
    V = V.reshape(b, n, n)
    # 参考：A_eff 的精确 eigh
    Wref, Vref = np.linalg.eigh(A_eff)
    hit_all, worst = [], 0.0
    for k in range(b):
        # 特征向量按 λ 排序后逐列对齐
        order = np.argsort(W[k])
        Vk = V[k][:, order]
        s = np.sign((Vk * Vref).sum(axis=0))
        s[s == 0] = 1.0
        diff = np.abs(Vk * s - Vref) - (1e-4 + 1e-4 * np.abs(Vref))
        hit = float(np.mean(diff <= 0))
        hit_all.append(hit)
        worst = max(worst, float(diff.max()))
    res = J.evaluate(A_eff, W.reshape(b, n)[0], V.reshape(b, n, n)[0])
    return dict(hit=min(hit_all), max_over=worst, lam_bad=res["n_lam_bad"],
                max_dW=res["max_dW"], orth=res["orth"], rec=res["rec"]), ""


if __name__ == "__main__":
    print(f"{(chr(99)+chr(101)+chr(108)+chr(108)):>5} {'n':>4} {'b':>2} {'U':>2} "
          f"{'④命中率':>10} {'max超限':>10} {'λ坏':>4} {'max|Δλ|':>9} {'‖QtQ-I‖':>9} {'重构':>9}")
    for tag, n, b, u in (("c2", 64, 4, 0), ("c8", 64, 4, 1),
                         ("c5", 50, 3, 0), ("c11", 50, 3, 1)):
        r, msg = one(n, b, u)
        if r is None:
            print(f"{tag:>5} {n:>4} {b:>2} {u:>2}  运行失败 {msg[:60]}")
            continue
        print(f"{tag:>5} {n:>4} {b:>2} {u:>2} {r['hit']:>10.6f} {r['max_over']:>10.2e} "
              f"{r['lam_bad']:>4} {r['max_dW']:>9.2e} {r['orth']:>9.2e} {r['rec']:>9.2e}")
