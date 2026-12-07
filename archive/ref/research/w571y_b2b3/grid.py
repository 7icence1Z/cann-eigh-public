#!/usr/bin/env python3
# [W571y-B2B3] 基线网格：n × uplo × mode，每个数字旁带 kernel md5 与 W/V 位指纹。
# 位指纹（W.md5 / V.md5）是本改造的对拍基准：纯搬移改造要求改后 W.md5、V.md5 逐位相同。
import sys, hashlib, tempfile, io, contextlib
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\tools\hostsim_kmax2")
import run as R

SHAPE = {16: 1, 50: 3, 64: 1, 200: 2, 256: 4}
MODES = {0: "random", 1: "cluster"}
NS = [16, 50, 64, 200, 256]
UPLOS = [0, 1]


def kernel_md5(v: Path) -> str:
    k = v / "linalg_eigh.cpp"
    return hashlib.md5(k.read_bytes()).hexdigest()


def main(variant: str, outpath: str, modes=(0, 1), seed=12345):
    # ★ 必须绝对路径：hostsim 的 wrapper 用 #include "<path>"，相对路径会按 wrapper 所在目录
    #   （.build/<sig>/）解析 ⇒ 报 "No such file"，或（更糟的情况）静默命中别的目录里的同名文件。
    #   本仓硬规则 9 的"路径断言"。
    v = Path(variant).resolve()
    assert v.is_absolute() and (v / "linalg_eigh.cpp").exists(), v
    km = kernel_md5(v)
    out = Path(tempfile.gettempdir()) / "hs_grid.bin"
    lines = [f"# variant={v.name} kernel_md5={km} seed={seed} blocks=1 (hostsim g++ -O2, PC)"]
    for mode in modes:
        for n in NS:
            for uplo in UPLOS:
                b = SHAPE[n]
                ok, msg = R.build_and_run(v, n, b, uplo, mode, seed, out, 1)
                if not ok:
                    lines.append(f"{MODES[mode]:9s} n={n:4d} uplo={uplo} batch={b} "
                                 f"md5={km} RUN-FAIL {msg[:160]}")
                    continue
                n2, b2, A, W, V = R.load_out(out)
                pr_raw, pr_sign, lam_err, orth, recon, fin, worst = R.score(A, W, V, n2, b2)
                hW = hashlib.md5(W.tobytes()).hexdigest()[:16]
                hV = hashlib.md5(V.tobytes()).hexdigest()[:16]
                lines.append(
                    f"{MODES[mode]:9s} n={n:4d} uplo={uplo} batch={b} md5={km} "
                    f"lam={lam_err:.3e} orth={orth:.3e} recon={recon:.3e} "
                    f"pr_raw={pr_raw:.4f} pr_sign={pr_sign:.6f} fin={fin} W={hW} V={hV}")
                print(lines[-1], flush=True)
    Path(outpath).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[written] {outpath}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="0,1")
    a = ap.parse_args()
    main(a.variant, a.out, tuple(int(x) for x in a.modes.split(",")))
