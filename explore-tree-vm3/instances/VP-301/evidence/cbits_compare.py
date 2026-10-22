#!/usr/bin/env python3
"""VP-301: CBITS 记录 vs VP-209 本地复刻值对照（hex/十进制/量级）。"""
import json
import struct

VP209 = {
    "c0": {"shape": (32, 16, 4, 4), "seed": 20261017, "C_lastlast": 0.766981244, "bits": 0x3F4458E2},
    "c6": {"shape": (32, 16, 4, 4), "seed": 20261018, "C_lastlast": 0.851926863, "bits": 0x3F5A17E1},
    "c1": {"shape": (192, 96, 4, 4), "seed": 20261017, "C_lastlast": -0.535517752, "bits": 0xBF0917B1},
    "c8": {"shape": (768, 384, 4, 4), "seed": 20261017, "C_lastlast": 0.271971345, "bits": 0x3E8B3FD4},
}

# 由本实例 CPU 仿真 CBITS 打印读到的值（bits 为 PRINTF 的 int32 十进制）
OBSERVED = {
    "c0": 1061443810,
    "c6": 1062868961,
    "c1": -1089923151,
    "c8": -1097782282,  # harness seed=20261017 连续流（VP-209 的 c8 用 gen_inputs 逐批 seed，输入不同）
}

LOGS = {
    "c0": "instances/VP-301/evidence/sim_b4.log",
    "c6": "instances/VP-301/evidence/sim_c6.log",
    "c1": "instances/VP-301/evidence/sim_c1.log",
    "c8": "instances/VP-301/evidence/sim_c8.log",
}


def u32(v):
    return v & 0xFFFFFFFF


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", u32(bits)))[0]


def classify(v):
    import math
    if v != v:
        return "NaN"
    if math.isinf(v):
        return "Inf"
    if v == 0.0:
        return "zero"
    a = abs(v)
    if a < 2.0 ** -126:
        return "denormal"
    _, e = math.frexp(a)
    return "normal(exp2=%d)" % (e - 1)


def main():
    rows = []
    for tag, ref in VP209.items():
        obs = OBSERVED[tag]
        if obs is None:
            rows.append({"case": tag, "status": "NOT_RUN"})
            continue
        v = f32(obs)
        rows.append({
            "case": tag,
            "shape": ref["shape"],
            "seed": ref["seed"],
            "observed_bits_dec": obs,
            "observed_bits_hex": "0x%08x" % u32(obs),
            "observed_val": v,
            "class": classify(v),
            "in_0p2_1p0": (0.2 <= abs(v) <= 1.0),
            "vp209_bits_hex": "0x%08x" % ref["bits"],
            "vp209_val": ref["C_lastlast"],
            "bits_match_vp209": (u32(obs) == ref["bits"]),
            "rel_err_vs_vp209": (abs(v - ref["C_lastlast"]) / abs(ref["C_lastlast"])),
            "same_magnitude_vp209": (abs(abs(v) - abs(ref["C_lastlast"])) / abs(ref["C_lastlast"]) <= 0.5),
            "note": ("逐位一致" if u32(obs) == ref["bits"] else "非逐位（输入流不同：harness 连续 RNG seed=20261017 vs VP-209 的 gen_inputs 逐批 seed=20261021..24）"),
            "log": LOGS[tag],
        })
    out = {"vp": "VP-301", "rows": rows}
    with open("/home/wzh/go/verimode3/instances/VP-301/evidence/cbits_compare.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
