#!/usr/bin/env python3
"""VP-310 J3: 每个候选真机实验的 EIG（期望信息增益，bits）。
模型：6 个互斥假设 + 观测映射（确定性或二值概率）。
EIG = H(prior) - sum_o P(o) * H(posterior | o)
"""
import json, math, os

HYP = {
    "H1_K3_C_last": ("K3: 毒值 = C[n-1][k-1]（x=C/R 数据通路）", 0.60),
    "H2_R_nn":      ("K1/K2: 回代分母 R[n-1][n-1] 固定 1e-2 参与", 0.10),
    "H3_writeback": ("写回/组装路径污染（ubSol/DataCopyPad/UB 越界）", 0.10),
    "H4_tolerance": ("平台容差/比较逻辑（数值对但 pr 判 0）", 0.10),
    "H5_shape_split": ("毒值机制随 shape 分叉（部分 case）", 0.05),
    "H6_multibatch": ("多 batch 循环/代码生成缺陷（W6 遗留）", 0.05),
}
NAMES = list(HYP)
FLAT = {h: "flat" for h in NAMES if h not in ("H1_K3_C_last", "H5_shape_split")}

def H(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0)

def norm(d):
    d = {k: v for k, v in d.items() if v > 0}
    s = sum(d.values())
    assert s > 0, d
    return {k: v / s for k, v in d.items()}

def eig(outcome_map, prior=None):
    prior = norm(prior or {h: HYP[h][1] for h in NAMES})
    h0 = H(list(prior.values()))
    joint = {}
    for h, spec in outcome_map.items():
        if h not in prior:
            continue
        if isinstance(spec, str):
            spec = [(spec, 1.0)]
        for o, p in spec:
            joint.setdefault(o, {})[h] = prior[h] * p
    exp_post, rows = 0.0, []
    for o, d in joint.items():
        po = sum(d.values())
        post = norm(d)
        ho = H(list(post.values()))
        exp_post += po * ho
        rows.append({"outcome": o, "p": round(po, 4),
                     "posterior": {k: round(v, 4) for k, v in post.items()},
                     "H_post_bits": round(ho, 4)})
    return round(h0 - exp_post, 4), rows, round(h0, 4)

def binary(h1_outcomes, other_outcomes, h1_prior=None):
    """H1 用概率分布；其余假设用 other_outcomes（默认 flat）。"""
    m = {"H1_K3_C_last": h1_outcomes, "H5_shape_split": [("partial", 0.5), ("flat", 0.5)]}
    for h in ("H2_R_nn", "H3_writeback", "H4_tolerance", "H6_multibatch"):
        m[h] = other_outcomes
    return m

EXPS = [
    ("E1 n-c-zero-shot (VP-211, 1 发)",
     "C[n-1][k-1] 置 0（仅 b3）：confirmation 判据 = c6/c8 pr 0->>=0.98 且 c0 1.0->0.984375（V61 指纹）",
     {"H1_K3_C_last": "confirm", "H5_shape_split": "partial",
      "H2_R_nn": "flat", "H3_writeback": "flat", "H4_tolerance": "flat", "H6_multibatch": "flat"}),
    ("E2 n-r-one-shot (VP-212, 1 发)",
     "R[n-1][n-1] 置 1.0（仅 b3）",
     {"H2_R_nn": "confirm", "H5_shape_split": "partial",
      "H1_K3_C_last": "flat", "H3_writeback": "flat", "H4_tolerance": "flat", "H6_multibatch": "flat"}),
    ("E3 n-writeback-probe (VP-213, 1 发)",
     "写回前 ubSol 最后元素置哨兵（不改 C/R），邻域 4 元素 bits",
     {"H3_writeback": "confirm", "H5_shape_split": "partial",
      "H1_K3_C_last": "flat", "H2_R_nn": "flat", "H4_tolerance": "flat", "H6_multibatch": "flat"}),
    ("E4 n01-c-bits (VP-301, 1 发)",
     "纯 PRINTF 读 C bits（不改数值；pr 必然与 V70 逐位相同）",
     {"H1_K3_C_last": [("bits_normal", 0.9), ("bits_abnormal", 0.05), ("no_output", 0.05)],
      "H2_R_nn": [("bits_normal", 0.95), ("no_output", 0.05)],
      "H3_writeback": [("bits_normal", 0.95), ("no_output", 0.05)],
      "H4_tolerance": [("bits_normal", 0.95), ("no_output", 0.05)],
      "H5_shape_split": [("bits_normal", 0.9), ("bits_abnormal", 0.05), ("no_output", 0.05)],
      "H6_multibatch": [("bits_normal", 0.95), ("no_output", 0.05)]}),
    ("E5 n03-c-compensate (VP-303, 1 发)",
     "QR RHS 投影 two-float 补偿（只改 1e-7 级舍入）",
     binary([("same", 0.9), ("improve", 0.1)],
            [("same", 0.95), ("improve", 0.05)])),
    ("E6 n06-colscale-probe (VP-306, 1 发)",
     "列均衡 + C bits 探针（改变列尺度）",
     binary([("bits_change", 0.5), ("same", 0.5)],
            [("same", 0.95), ("bits_change", 0.05)])),
    ("E7 n04-mgs2 (VP-304, 1 发)",
     "MGS2 替换 Householder（重写 QR 数据通路）",
     binary([("improve", 0.3), ("same_worse", 0.7)],
            [("same_worse", 0.9), ("improve", 0.1)])),
]

out = {"prior": {h: {"desc": HYP[h][0], "p": HYP[h][1]} for h in NAMES},
       "H_prior_bits": round(H([HYP[h][1] for h in NAMES]), 4),
       "experiments": []}

for name, desc, omap in EXPS:
    e, rows, h0 = eig(omap)
    e_u, _, _ = eig(omap, {h: 1.0 / len(NAMES) for h in NAMES})
    out["experiments"].append({"experiment": name, "desc": desc,
                               "EIG_bits_weighted": e, "EIG_bits_uniform": e_u,
                               "n_outcomes": len(rows), "observations": rows})

# ---- 3 发序列的条件 EIG 与加权累计 ----
post_flat = norm({"H2_R_nn": 0.10, "H3_writeback": 0.10, "H4_tolerance": 0.10, "H6_multibatch": 0.05})
e2_cond, _, _ = eig({"H2_R_nn": "confirm", "H3_writeback": "flat",
                     "H4_tolerance": "flat", "H6_multibatch": "flat"}, post_flat)
post_flat2 = norm({"H3_writeback": 0.10, "H4_tolerance": 0.10, "H6_multibatch": 0.05})
e3_cond, _, _ = eig({"H3_writeback": "confirm", "H4_tolerance": "flat",
                     "H6_multibatch": "flat"}, post_flat2)

e1 = out["experiments"][0]["EIG_bits_weighted"]
p_e1_flat = 0.35                      # P(H2)+P(H3)+P(H4)+P(H6)
p_e2_flat_given = 0.30 / 0.35         # post_flat 中 H3+H4+H6 的质量
out["sequence"] = {
    "E1": {"EIG_bits": e1, "terminate_prob": 0.65,
           "terminate_note": "P(H1)+P(H5)=0.65：一次定案或转 per-case 分支"},
    "E2_given_E1_flat": {"conditional_EIG_bits": e2_cond,
                         "weight_P(E1 flat)": p_e1_flat,
                         "weighted_contribution_bits": round(p_e1_flat * e2_cond, 4)},
    "E3_given_E1E2_flat": {"conditional_EIG_bits": e3_cond,
                           "weight_P(E1&E2 flat)": round(p_e1_flat * p_e2_flat_given, 4),
                           "weighted_contribution_bits": round(p_e1_flat * p_e2_flat_given * e3_cond, 4)},
    "cumulative_weighted_bits": round(e1 + p_e1_flat * e2_cond
                                      + p_e1_flat * p_e2_flat_given * e3_cond, 4),
    "H_prior_bits": out["H_prior_bits"],
    "chain_check": "累计 <= H(prior)（链式法则）",
}

# ---- 敏感性：P(H1) 变化 / PRINTF 可见性 ----
sens = {"P_H1_cases": [], "printf_visibility": []}
for p1 in (0.4, 0.5, 0.6, 0.7, 0.8):
    rest = 1 - p1
    prior = {"H1_K3_C_last": p1, "H2_R_nn": rest * 0.4, "H3_writeback": rest * 0.3,
             "H4_tolerance": rest * 0.2, "H5_shape_split": rest * 0.05,
             "H6_multibatch": rest * 0.05}
    e, _, _ = eig(EXPS[0][2], prior)
    sens["P_H1_cases"].append({"P_H1": p1, "E1_EIG_bits": e})
e4_vis, _, _ = eig(EXPS[3][2])
for p_vis in (0.0, 0.5, 1.0):
    # 不可见时所有假设输出 no_output（信息 0）
    sens["printf_visibility"].append({"p_visible": p_vis,
                                      "E4_EIG_bits": round(p_vis * e4_vis / 0.95, 4)})
out["sensitivity"] = sens
out["ranking_rule"] = ("排序键 = EIG_bits_weighted desc（每发成本相同 => EIG 即每发效率）；"
                       "同 EIG 时按终止概率与依赖关系排。")

os.makedirs("/home/wzh/go/verimode3/instances/VP-310/evidence", exist_ok=True)
json.dump(out, open("/home/wzh/go/verimode3/instances/VP-310/evidence/eig_table.json", "w"),
          ensure_ascii=False, indent=2)

print("H(prior) =", out["H_prior_bits"], "bits;  log2(6) =", round(math.log2(6), 4))
print(f"{'experiment':45s} {'EIG(w)':>8s} {'EIG(u)':>8s} {'#out':>5s}")
for x in out["experiments"]:
    print(f"{x['experiment']:45s} {x['EIG_bits_weighted']:8.4f} {x['EIG_bits_uniform']:8.4f} {x['n_outcomes']:5d}")
print("sequence:", json.dumps(out["sequence"], ensure_ascii=False))
print("sensitivity:", json.dumps(sens, ensure_ascii=False))
