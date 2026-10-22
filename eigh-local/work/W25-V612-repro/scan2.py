#!/usr/bin/env python3
"""VP-612 参数扫描：uplo=0 下极值动态范围 / 更小 gap，找 ≥1% 反号。"""
import json
import os
import sys

sys.path.insert(0, "/tmp/vm3-VP-612-sim")
import report as R
import sweep as S

CONFIGS = []
def add(name, env):
    CONFIGS.append((name, env, 0))

for lo, hi in [("1e-8", "1e8"), ("1e-6", "1e8"), ("1e-4", "1e6"),
               ("1e-8", "1e6"), ("1e-6", "1e3"), ("1e-9", "1e-3"),
               ("1e-12", "1e-6"), ("1e-6", "1e-6bogus")]:
    if "bogus" in hi: continue
    add(f"L_{lo}_{hi}", {"SIM_A_DIST": "diag_range", "SIM_DR_LO": lo, "SIM_DR_HI": hi, "SIM_DR_LOG": "1"})
for gap in ["1e-9", "1e-11", "1e-13"]:
    for pn in ["6", "12"]:
        add(f"P_gap{gap}_n{pn}", {"SIM_A_DIST": "pairs", "SIM_PAIR_GAP": gap, "SIM_PAIR_N": pn})
for gap in ["1e-9", "1e-11"]:
    for g in ["4", "2"]:
        add(f"N_gap{gap}_g{g}", {"SIM_A_DIST": "nearmerge", "SIM_NM_GAP": gap, "SIM_NM_GROUP": g, "SIM_NM_RANGE": "1"})
for k in ["6", "10"]:
    add(f"R_k{k}", {"SIM_A_DIST": "repeat_eig", "SIM_REP_K": k})
for sc in ["1e-3", "1e3"]:
    add(f"C_cl{sc}", {"SIM_A_DIST": "clustered", "SIM_CL_SCALE": sc})

SEEDS = [1, 2]


def main():
    res = []
    for name, env, uplo in CONFIGS:
        for seed in SEEDS:
            try:
                r = S.run(name, env, uplo, seed)
            except Exception as e:
                print(f"!! {name} s{seed} {e}")
                continue
            res.append(r)
            if "error" in r:
                print(f"!! {name} s{seed} ERR {r['error']}")
                continue
            print(f"[{name} s{seed}] fullflip={r['full_flip_cols']}/{r['total_cols']} "
                  f"part={r['part_flip_cols']} elem={r['elem_flip']}/{r['total_elems']}"
                  f"({r['elem_flip_rate']:.2%}) pr_V={r['pr_V']:.4f} nan={r['nan_any']} "
                  f"λrel={r['lam_relmax_max']:.1e} mingap={r['min_gap_rel_min']:.1e}", flush=True)
    outj = "/home/wzh/go/verimode3/instances/VP-612/evidence/scan2_results.json"
    with open(outj, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"-> {outj}")


if __name__ == "__main__":
    sys.exit(main())
