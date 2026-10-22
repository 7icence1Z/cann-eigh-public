#!/usr/bin/env python3
"""VP-612 J1/J2：12 组输入族 × 3 seeds × n=50 b=3 本地 sim 扫描。"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "/tmp/vm3-VP-612-sim")
import report as R

APP = "/tmp/vm3-VP-612-sim/build_tmp/app"
OUT = "/tmp/vm3-VP-612-sim/outs"
EVID = "/home/wzh/go/verimode3/instances/VP-612/evidence"
os.makedirs(OUT, exist_ok=True)

# (family_name, SIM env dict, uplo)
FAMILIES = [
    ("F01_lcg",                    {"SIM_A_DIST": "lcg"}, 0),
    ("F02_randn",                  {"SIM_A_DIST": "randn"}, 0),
    ("F03_widespec",               {"SIM_A_DIST": "widespec"}, 0),
    ("F04_pairs_gap1e-7",          {"SIM_A_DIST": "pairs", "SIM_PAIR_GAP": "1e-7", "SIM_PAIR_N": "6"}, 0),
    ("F05_nearmerge_gap1e-7_g8",   {"SIM_A_DIST": "nearmerge", "SIM_NM_GAP": "1e-7", "SIM_NM_GROUP": "8"}, 0),
    ("F06_clustered",              {"SIM_A_DIST": "clustered"}, 0),
    ("F07_diag_range_lin_1e6",     {"SIM_A_DIST": "diag_range", "SIM_DR_LO": "1e-6", "SIM_DR_HI": "1e6", "SIM_DR_LOG": "0"}, 0),
    ("F08_diag_range_log_1e6",     {"SIM_A_DIST": "diag_range", "SIM_DR_LO": "1e-6", "SIM_DR_HI": "1e6", "SIM_DR_LOG": "1"}, 0),
    ("F09_repeat_eig_k3",          {"SIM_A_DIST": "repeat_eig", "SIM_REP_K": "3"}, 0),
    ("F10_sign_conv",              {"SIM_A_DIST": "sign_conv"}, 0),
    ("F11_pos_mat_pf",             {"SIM_A_DIST": "pos_mat", "SIM_PF_SHIFT": "1e4"}, 0),
    ("F12_offdiag_dom",            {"SIM_A_DIST": "offdiag_dom", "SIM_OD_SCALE": "1e3", "SIM_OD_DIAG": "1e-2"}, 0),
]
# uplo=1 对照（输入侧口径探针）：同一批近简并/大动态族
UPLO1_EXTRA = [
    ("U11_lcg_uplo1",        {"SIM_A_DIST": "lcg"}, 1),
    ("U12_diag_range_uplo1", {"SIM_A_DIST": "diag_range", "SIM_DR_LO": "1e-6", "SIM_DR_HI": "1e6"}, 1),
    ("U14_pairs_uplo1",      {"SIM_A_DIST": "pairs", "SIM_PAIR_GAP": "1e-7", "SIM_PAIR_N": "6"}, 1),
]

SEEDS = [1, 2, 3]
N, B = 50, 3


def run(fam, env, uplo, seed):
    tag = f"{fam}_s{seed}"
    path = f"{OUT}/{tag}.txt"
    e = dict(os.environ)
    e.update(env)
    t0 = time.time()
    p = subprocess.run([APP, str(N), str(B), str(uplo), str(seed), path],
                       env=e, capture_output=True, text=True, timeout=1800)
    dt = time.time() - t0
    log = f"{OUT}/{tag}.log"
    with open(log, "w") as fh:
        fh.write(f"$ APP {N} {B} {uplo} {seed} {path}\n# env: {env}\n# rc={p.returncode} wall={dt:.1f}s\n")
        fh.write(p.stdout)
        fh.write(p.stderr[-4000:])
    if p.returncode != 0 or not os.path.exists(path):
        return dict(label=fam, seed=seed, uplo=uplo, error=f"rc={p.returncode}",
                    stderr=p.stderr[-800:], wall=dt, path=path)
    out = R.main_and_capture(path, fam)
    out.update(family=fam, seed=seed, uplo=uplo, wall=dt, env=env, path=path)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    fams = FAMILIES + UPLO1_EXTRA
    if only:
        fams = [f for f in fams if only in f[0]]
    res = []
    for fam, env, uplo in fams:
        for seed in SEEDS:
            r = run(fam, env, uplo, seed)
            res.append(r)
            if "error" in r:
                print(f"!! {fam} s{seed} ERROR {r['error']}")
            else:
                print(f"[{fam} s{seed}] fullflip={r['full_flip_cols']}/{r['total_cols']} "
                      f"part={r['part_flip_cols']} elem_flip={r['elem_flip']}/{r['total_elems']} "
                      f"({r['elem_flip_rate']:.2%}) pr_V={r['pr_V']:.6f} nan={r['nan_any']} "
                      f"λrel={r['lam_relmax_max']:.2e} mingap={r['min_gap_rel_min']:.2e} {r['wall']:.1f}s",
                      flush=True)
    outj = "/home/wzh/go/verimode3/instances/VP-612/evidence/sweep_results.json"
    with open(outj, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\n-> {outj}")


if __name__ == "__main__":
    sys.exit(main())
