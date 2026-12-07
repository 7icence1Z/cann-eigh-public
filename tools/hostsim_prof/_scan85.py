# -*- coding: utf-8 -*-
"""w85-acc 扫描：找「少数几个坏根」的触发样本。
families 在 judge 的 5 族之外补：degen2/degen4（精确重根）、expdecay（指数衰减谱）、
gap1e6（相邻间隔比 1e6）、laplacian_unnorm。
每个矩阵记录：坏根数、坏根编号、max ratio = max|dW|/(atol+rtol|λ|)。"""
import sys, os, tempfile, json
sys.path.insert(0, r"D:\cann2026\tools\hostsim_w82")
import numpy as np, judge, run as R
from pathlib import Path

TMP = Path(tempfile.gettempdir())
ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
VAR = {"w84": ROOT / "w84-dlaed6", "w77": ROOT / "w77-safe-v2"}
CASE_DIR = ROOT / "w85-acc" / "cases"
CASE_DIR.mkdir(parents=True, exist_ok=True)
ATOL = RTOL = 1e-4
CH = 40


def gen(n, fam, uplo, seed):
    """返回 (A_in float32, A_eff float64)，尾部与 judge.make_A 一致（垃圾三角）。"""
    rng = np.random.default_rng(seed)
    if fam == "random":
        B = rng.standard_normal((n, n)); A = B + B.T
    elif fam == "cluster":
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-4 * 2.5)
        A = (Q * d) @ Q.T
    elif fam == "tight":
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-6 * 2.5)
        A = (Q * d) @ Q.T
    elif fam == "laplacian":
        W = rng.uniform(0.1, 1.0, (n, n)); W = np.triu(W, 1); W = W + W.T
        A = np.diag(W.sum(1)) - W
    elif fam == "scaled":
        B = rng.standard_normal((n, n)); A = (B + B.T) * 1e3
    elif fam == "degen2":                      # 每 2 个一根（精确重根）
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.repeat(rng.uniform(0.5, 2.5, (n + 1) // 2), 2)[:n]
        A = (Q * d) @ Q.T
    elif fam == "degen4":                      # 每 4 个一根
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.repeat(rng.uniform(0.5, 2.5, (n + 3) // 4), 4)[:n]
        A = (Q * d) @ Q.T
    elif fam == "expdecay":                    # 谱指数衰减 2^-k（条件数 ~2^n）
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(2.0 ** (-np.arange(n) / 8.0))
        A = (Q * d) @ Q.T
    elif fam == "gap1e6":                      # 一半聚集 + 一个 1e6 大间隙
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        d[-1] = d[-2] + 1e6 * 2.5
        A = (Q * d) @ Q.T
    else:
        raise ValueError(fam)
    Ai = A.astype(np.float32)
    Ai = np.tril(Ai) + np.tril(Ai, -1).T
    A_in = Ai.astype(np.float32).copy()
    if uplo == 0:
        A_in[np.triu_indices(n, 1)] = 1e6
        A_eff = np.tril(A_in) + np.tril(A_in, -1).T
    else:
        A_in[np.tril_indices(n, -1)] = 1e6
        A_eff = np.triu(A_in) + np.triu(A_in, 1).T
    return A_in.astype(np.float32), A_eff.astype(np.float64)


def run_chunk(v, n, uplo, fam, seeds, tag):
    mats, effs = [], []
    for s in seeds:
        ai, ae = gen(n, fam, uplo, s)
        mats.append(ai); effs.append(ae)
    mats = np.stack(mats).astype(np.float32)
    mf = TMP / f"s85_{tag}.bin"
    mats.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / f"s85_out_{tag}.bin"
    ok, msg = R.build_and_run(v, n, len(seeds), uplo, 9, 0, out, blocks=min(len(seeds), 40))
    if not ok:
        return None, msg
    n2, b, A, W, V = R.load_out(out)
    res = []
    for k in range(b):
        Wk = W.reshape(b, n)[k]
        Vk = V.reshape(b, n, n)[k]
        Wr = np.linalg.eigvalsh(effs[k])
        dW = np.abs(Wk - Wr)
        tol = ATOL + RTOL * np.abs(Wr)
        ratio = dW / tol
        bad = np.where(dW > tol)[0]
        orth = float(np.linalg.norm(Vk.T @ Vk - np.eye(n)))
        rec = float(np.linalg.norm(effs[k] - (Vk * Wk) @ Vk.T) / (np.linalg.norm(effs[k]) + 1e-30))
        res.append(dict(nbad=int(bad.size), idx=[int(i) for i in bad],
                        ratio=float(ratio.max(initial=0.0)),
                        dW=float(dW.max(initial=0.0)),
                        badW=[float(Wr[i]) for i in bad], badlam=[float(Wk[i]) for i in bad],
                        orth=orth, rec=rec))
    return res, ""


FAMS = ["random", "cluster", "tight", "degen2", "degen4", "expdecay", "gap1e6", "laplacian"]
PLAN = [(64, 300), (100, 300), (128, 300), (200, 300)]
detail = []
only = sys.argv[1] if len(sys.argv) > 1 else ""
for fam in FAMS:
    if only and fam != only:
        continue
    for n, nmax in PLAN:
        for uplo in (0, 1):
            seeds = list(range(1, nmax + 1))
            for c0 in range(0, len(seeds), CH):
                chunk = seeds[c0:c0 + CH]
                tag = f"{fam}_{n}_{uplo}_{c0}"
                res, msg = run_chunk(VAR["w84"], n, uplo, fam, chunk, "b" + tag)
                if res is None:
                    print("RUNFAIL", tag, msg[:200], flush=True)
                    continue
                for s, r in zip(chunk, res):
                    r.update(fam=fam, n=n, uplo=uplo, seed=s)
                    detail.append(r)
            sub = [d for d in detail if d["fam"] == fam and d["n"] == n and d["uplo"] == uplo]
            trig = [d for d in sub if d["nbad"] > 0]
            print("%-10s n=%3d U%d 扫=%-4d 触发=%-3d 最坏ratio=%.2f %s" % (
                fam, n, uplo, len(sub), len(trig),
                max([d["ratio"] for d in sub] or [0]),
                ("坏根数=" + str(sorted(set(d["nbad"] for d in trig)))) if trig else ""), flush=True)
            json.dump(detail, open(TMP / "scan85.json", "w"))

trig = [d for d in detail if d["nbad"] > 0]
print("\n=== 总矩阵 %d，触发 %d ===" % (len(detail), len(trig)))
for d in sorted(trig, key=lambda x: -x["ratio"])[:40]:
    print("%-10s n=%3d U%d seed=%-4d nbad=%-3d ratio=%-10.1f idx=%s badW=%s" % (
        d["fam"], d["n"], d["uplo"], d["seed"], d["nbad"], d["ratio"], d["idx"][:8],
        ["%.3g" % w for w in d["badW"][:6]]))
