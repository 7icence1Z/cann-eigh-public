#!/usr/bin/env python3
# [W571y-B2B3] 直接调用 hostsim 的 build_and_run 并打印 kernel 的 stderr（探针输出）。
import sys, hashlib, tempfile
from pathlib import Path
sys.path.insert(0, r"D:\cann2026\ref\tools\hostsim_kmax2")
import run as R


def kernel_md5(v: Path) -> str:
    k = v / "linalg_eigh.cpp"
    if not k.exists():
        k = v / "op_kernel" / "linalg_eigh.cpp"
    return hashlib.md5(k.read_bytes()).hexdigest()


def one(variant: str, n: int, batch: int, uplo: int, mode: int = 0, seed: int = 12345, blocks: int = 1):
    v = Path(variant)
    out = Path(tempfile.gettempdir()) / "hs_b2b3.bin"
    ok, msg = R.build_and_run(v, n, batch, uplo, mode, seed, out, blocks)
    tag = f"n={n} batch={batch} uplo={uplo} mode={mode} seed={seed} blocks={blocks}"
    print(f"\n=== {v.name} | kernel md5={kernel_md5(v)} | {tag} | ok={ok}")
    if not ok:
        print(msg)
        return None
    for line in msg.splitlines():
        if "PROBE" in line:
            print("   " + line.strip())
    n2, b2, A, W, V = R.load_out(out)
    pr_raw, pr_sign, lam_err, orth, recon, fin, worst = R.score(A, W, V, n2, b2)
    print(f"    score: pr_raw={pr_raw:.6f} pr_sign={pr_sign:.6f} lam_err={lam_err:.3e} "
          f"orth={orth:.3e} recon={recon:.3e} fin={fin}")
    # 逐位指纹：给对拍用
    import numpy as np
    hW = hashlib.md5(W.tobytes()).hexdigest()
    hV = hashlib.md5(V.tobytes()).hexdigest()
    print(f"    bitprint: W.md5={hW} V.md5={hV}")
    return (hW, hV, lam_err, orth, recon)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--uplo", type=int, default=0)
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--blocks", type=int, default=1)
    a = ap.parse_args()
    one(a.variant, a.n, a.batch, a.uplo, a.mode, a.seed, a.blocks)
