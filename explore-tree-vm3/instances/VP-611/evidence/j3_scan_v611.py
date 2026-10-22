#!/usr/bin/env python3
"""VP-611 J3 扫描：同一批 A 分布 × seeds 跑 base / v1(lapack 原样) / v2(f32 域适配IScale)，对拍 numpy.linalg.eigh。
输出 jsonl：每行一个 (app,dist,seed,batch) 的 er/pr/flip/erw/lam_relmax。
用法: scan_v611.py <out.jsonl> <seeds> <app:label,...>
"""
import json, os, subprocess, sys, time
import numpy as np

RTOL = ATOL = 5e-3
DISTS = [
    ("pairs",     {}),
    ("nearmerge", {}),
    ("diagwide",  {}),
    ("uniscale",  {"SIM_U_SCALE": "1e-7"}),   # ANORM≈1e-7 < SSFMIN(f32)=7.63e-6 ⇒ ISCALE=2
    ("uniscale",  {"SIM_U_SCALE": "1e20"}),   # ANORM≈1e20 > SSFMAX(f32)=3.07e18 ⇒ ISCALE=1
]

def run(app, dist, extra, n, batch, seed, out):
    env = dict(os.environ); env["SIM_A_DIST"] = dist; env.update(extra)
    t0 = time.time()
    r = subprocess.run([app, str(n), str(batch), "0", str(seed), out],
                       env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0:
        return {"error": f"rc={r.returncode}", "stderr": r.stderr[-400:]}, dt
    with open(out) as fh:
        head = fh.readline().split()
        n2, b2 = int(head[0]), int(head[1])
        vals = [float(x) for x in fh]
    it = iter(vals); recs = []
    for b in range(b2):
        A = np.array([next(it) for _ in range(n2*n2)]).reshape(n2, n2)
        w = np.array([next(it) for _ in range(n2)])
        V = np.array([next(it) for _ in range(n2*n2)]).reshape(n2, n2)
        lam, Q = np.linalg.eigh(A, UPLO="L")
        mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
        er = mism.sum() / Q.size
        flip = sum(1 for j in range(n2) if np.dot(V[:, j], Q[:, j]) < 0)
        erw_ = ~np.isclose(w, lam, rtol=RTOL, atol=ATOL)
        lam_rel = float(np.max(np.abs(w - lam) / np.maximum(np.abs(lam), 1e-300)))
        recs.append({"pr_V": 1 - er, "er": er, "flip": flip, "flip_ratio": flip / n2,
                     "pr_w": 1 - erw_.sum() / lam.size, "lam_relmax": lam_rel,
                     "nan_in_V": int(np.isnan(V).sum()), "nan_in_w": int(np.isnan(w).sum())})
    return {"batches": recs}, dt

def main():
    out_jsonl, seeds, applist = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    apps = [a.split(":", 1) for a in applist.split(",")]
    os.makedirs("/tmp/vm3-VP-611-simout", exist_ok=True)
    with open(out_jsonl, "w") as fo:
        for app, label in apps:
            for dist, extra in DISTS:
                for seed in seeds:
                    tag = dist + (("_"+extra["SIM_U_SCALE"]) if extra else "")
                    outf = f"/tmp/vm3-VP-611-simout/{label}_{tag}_s{seed}.txt"
                    res, dt = run(app, dist, extra, 50, 3, seed, outf)
                    rec = {"app": label, "dist": tag, "seed": seed, "n": 50, "batch": 3,
                           "elapsed_s": round(dt, 2), **res}
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
                    if "error" in rec:
                        print(f"{label:8s} {tag:18s} s{seed}: ERROR {rec['error']}")
                    else:
                        b = rec["batches"]
                        print(f"{label:8s} {tag:18s} s{seed}: flip={[x['flip'] for x in b]} "
                              f"prV={[round(x['pr_V'],4) for x in b]} "
                              f"nanV={[x['nan_in_V'] for x in b]} lamrel={[f'{x['lam_relmax']:.1e}' for x in b]} ({dt:.1f}s)")

if __name__ == "__main__":
    main()
