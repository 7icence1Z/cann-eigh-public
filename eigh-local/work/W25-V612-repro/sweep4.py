#!/usr/bin/env python3
"""补测：log 谱族 seed 1..12，统计真整列反号列的分布（看能否达 3 列=2%）。"""
import json
import sys

sys.path.insert(0, "/tmp/vm3-VP-612-sim")
import sweep as S
import summarize as M

CFGS = [
    ("L_1e-8_1e6", {"SIM_A_DIST": "diag_range", "SIM_DR_LO": "1e-8", "SIM_DR_HI": "1e6", "SIM_DR_LOG": "1"}),
    ("L_1e-6_1e3", {"SIM_A_DIST": "diag_range", "SIM_DR_LO": "1e-6", "SIM_DR_HI": "1e3", "SIM_DR_LOG": "1"}),
    ("L_1e-9_1e-3", {"SIM_A_DIST": "diag_range", "SIM_DR_LO": "1e-9", "SIM_DR_HI": "1e-3", "SIM_DR_LOG": "1"}),
]
SEEDS = list(range(1, 13))
rows = []
for name, env in CFGS:
    for s in SEEDS:
        r = S.run(name, env, 0, s)
        a = M.strict(f"{S.OUT}/{name}_s{s}.txt")
        a["family"] = name
        rows.append(a)
        print(f"{name:12s} s{s:2d} realflip={a['real_flip']}/{a['tot_cols']} "
              f"near={a['near_flip']} mixed={a['mixed']} nan_col={a['nan_cols']} "
              f"contam={a['contam']} pr_V={a['pr_V']:.4f} λrel={a['lam_relmax']:.1e} "
              f"mingap={a['mingap_rel']:.1e}", flush=True)
out = "/home/wzh/go/verimode3/instances/VP-612/evidence/sweep4_logspec_12seeds.json"
json.dump(rows, open(out, "w"), indent=1)
print("->", out)
