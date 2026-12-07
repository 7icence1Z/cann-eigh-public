# -*- coding: utf-8 -*-
"""refcases.py —— 用队里 ref/ 的真实用例集（16 例，含 n=512/batch=64/1e30 垃圾/退化谱）
按题面三项指标评测指定变体。

用法：
    python refcases.py <变体目录> [--maxn 200] [--only 名字片段]
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run as R    # noqa: E402

REF = Path(r"D:\cann2026\CANNJudge-总库\01-核心资产\eigh工程\ref")
CASES = REF / "cases"
TMP = Path(tempfile.gettempdir())
ATOL = RTOL = 1e-4


def a_eff(A, uplo):
    n = A.shape[-1]
    A = np.asarray(A, dtype=np.float64)
    if uplo == "L":
        return np.tril(A) + np.tril(A, -1).transpose(0, 2, 1)
    return np.triu(A) + np.triu(A, 1).transpose(0, 2, 1)


def evaluate(Aef, W, V):
    n = Aef.shape[-1]
    Wref = np.linalg.eigvalsh(Aef)
    dW = np.abs(W - Wref)
    lam_bad = int((dW > ATOL + RTOL * np.abs(Wref)).sum())
    orth = float(np.linalg.norm(np.matmul(np.swapaxes(V, -1, -2), V)
                                - np.eye(n), axis=(-2, -1)).max())
    rec = float(np.linalg.norm(Aef - np.matmul(V * W[:, None, :],
                                               np.swapaxes(V, -1, -2)), axis=(-2, -1)).max()
                / (np.linalg.norm(Aef, axis=(-2, -1)).max() + 1e-30))
    ok = (lam_bad == 0 and orth <= 1e-4 and rec <= 1e-4)
    return dict(lam_bad=lam_bad, max_dW=float(dW.max()), orth=orth, rec=rec, ok=ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--maxn", type=int, default=200)
    ap.add_argument("--only", default="")
    ap.add_argument("--blocks", type=int, default=0)
    a = ap.parse_args()
    v = Path(a.variant)
    man = json.loads((CASES / "manifest.json").read_text(encoding="utf-8"))
    items = man if isinstance(man, list) else man.get("cases", man)
    print(f"变体 {v.name}  用例目录 {CASES}")
    print(f"{'case':<30} {'n':>4} {'b':>3} {'U':>2} {'λ坏':>4} {'max|Δλ|':>10} "
          f"{'orth':>10} {'recon':>10}  判定")
    nfail = 0
    for it in items:
        name = it["name"] if isinstance(it, dict) else str(it)
        if a.only and a.only not in name:
            continue
        f = CASES / f"{name}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        A = d["A"]
        uplo = str(d["uplo"]) if "uplo" in d.files else "L"
        n = A.shape[-1]
        batch = int(np.prod(A.shape[:-2])) or 1
        if n > a.maxn:
            print(f"{name:<30} {n:>4} {batch:>3} {uplo:>2} 跳过(n>{a.maxn})")
            continue
        mf = TMP / "refcase_in.bin"
        np.ascontiguousarray(A, dtype=np.float32).tofile(mf)
        os.environ["EIGH_MATRIX_FILE"] = str(mf)
        out = TMP / "refcase_out.bin"
        blocks = a.blocks if a.blocks else min(batch, 40)
        ok, msg = R.build_and_run(v, n, batch, 0 if uplo == "L" else 1, 9, 0, out, blocks=blocks)
        if not ok:
            print(f"{name:<30} {n:>4} {batch:>3} {uplo:>2} 运行失败: {msg[:60]}")
            nfail += 1
            continue
        n2, b, _A, W, V = R.load_out(out)
        Aef = a_eff(A.reshape(batch, n, n) if batch > 1 else A.reshape(1, n, n), uplo)
        W = W.reshape(batch, n)
        V = V.reshape(batch, n, n)
        r = evaluate(Aef, W, V)
        if not r["ok"]:
            nfail += 1
        print(f"{name:<30} {n:>4} {batch:>3} {uplo:>2} {r['lam_bad']:>4} {r['max_dW']:>10.2e} "
              f"{r['orth']:>10.2e} {r['rec']:>10.2e}  {'PASS' if r['ok'] else '*** FAIL ***'}")
    print(f"\n失败用例: {nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
