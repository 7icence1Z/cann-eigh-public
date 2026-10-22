#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json

p = "/home/wzh/go/verimode3/instances/L-17/evidence/gm_count.json"
d = json.load(open(p, encoding="utf-8"))
print("static_call_site_count", d["static_call_site_count"], "grep_c_lines", d["grep_c_lines"])
g = d["g3a_768_384_4"]
print("G3a(k=4) terms:", json.dumps(g["terms"], ensure_ascii=False))
print("sim_total", g["sim_total"], "closed", g["closed_form_total"], "match", g["match"],
      "ms@100ns", g["ms_100ns_per_call"])
print("verdict_math", json.dumps(d["verdict_math"], ensure_ascii=False))
print("qr_per_column", json.dumps(d["qr_per_column"], ensure_ascii=False))
for name in ["m768_n384_k1", "m768_n384_k2", "m768_n384_k8", "m768_n384_k16", "m768_n384_k64"]:
    print(name, d["cases"][name]["sim_total"], d["cases"][name]["ms_100ns_per_call"],
          "ratio_vs_2.8ms", round(d["cases"][name]["ratio_vs_2800us"], 3))
