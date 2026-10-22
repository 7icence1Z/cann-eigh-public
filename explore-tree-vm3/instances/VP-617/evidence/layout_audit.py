#!/usr/bin/env python3
"""VP-617 / J2：从 kernel 段布局常量复算 UB / GM 尺寸，判定越界。
只做算术复算（常量逐条对应源码行号，见注释），不执行任何平台调用。
用法：python3 layout_audit.py [out.json]
"""
import json
import sys


def n200opt_layout(n):
    """复刻 submit/code/op_kernel/linalg_eigh.cpp L3042-3085 的 Process 布局（槽单位，除注明外）。"""
    P = 0
    seg = {}
    seg["AB"] = P; P += n * n                 # L3044
    seg["ZB"] = P; P += n * n                 # L3045
    seg["VB"] = P; P += n * n                 # L3046
    seg["QL"] = P; P += n * n + 8             # L3047
    seg["TMP"] = P; P += n * n + 8            # L3048
    seg["S"] = P; P += n * n + 8              # L3049
    sBase = P                                 # L3058
    for name, size in (("DB", n + 2), ("EB", n + 2), ("TB2", n + 2), ("CB", n + 2),
                       ("SBt", n + 2), ("DLM", 2 * n + 60), ("WB", n + 2), ("Z1", n + 2),
                       ("SC1", n + 2), ("SC2", n + 2), ("SC3", n + 2)):
        seg[name] = P
        P += size
    sEnd = P                                  # L3070
    QB = P * 2                                # L3083 (float 单位)
    ZBT = QB + n * n                          # L3085 (float 单位)
    wsSlots = 8 * n * n + 16 * n + 256        # L2883 kernel / host perCore
    slice_floats = wsSlots * 2                # 每核切片 float 数
    # TransposeGm(L2524-2525) 与 M1DBacktransformGm(L2540) 都按「槽单位」再 ×2
    zbt_end_used = 2 * (ZBT + n * n)
    q_end_used = QB + n * n
    return {
        "n": n,
        "P_slots": P,
        "sBase": sBase, "sEnd": sEnd, "sSize_slots": sEnd - sBase,
        "small_ub_floats": 2 * (12 * n + 80),
        "bkt_ub_floats": 16 * n * 2 + n * 2,
        "QB_float": QB, "ZBT_float": ZBT,
        "wsSlots": wsSlots, "slice_floats": slice_floats, "slice_bytes": slice_floats * 4,
        "q_end_used_float": q_end_used,
        "q_ok": q_end_used <= slice_floats,
        "zbt_end_used_float": zbt_end_used,
        "zbt_ok": zbt_end_used <= slice_floats,
        "zbt_overflow_floats": max(0, zbt_end_used - slice_floats),
        "zbt_overflow_bytes": max(0, zbt_end_used - slice_floats) * 4,
        "zbt_overflow_bytes_per_48core": max(0, zbt_end_used - slice_floats) * 4 * 48,
        # 若把 ZBT 改回槽单位（应为 P + n*n），需要多少
        "zbt_slot_unit_needed_floats": 2 * ((P + n * n) + n * n),
    }


def n200opt_ub(n):
    """UB InitBuffer 实况（L2892-2903）+ 守护公式（L2863）。"""
    aRows = n if n <= 50 else (16 if n <= 128 else 8)
    m1Floats = (6 * n * n + 10 * n + 16) if n <= 25 else ((12 * n * n + 24 * n + 208) if n <= 50 else 8)
    iFloats = 6 * (n + 8) if n <= 200 else 8
    bkt = 16 * n * 2 + n * 2 if n > 128 else 4
    small = 2 * (12 * n + 80) if n > 128 else 4
    tA = aRows * n
    tQ = (n * n) if n <= 128 else 16
    t = {"tA": tA * 4, "tQ": tQ * 4, "tw": n * 4, "tM1": m1Floats * 4,
         "tI": iFloats * 4, "tBkt": bkt * 4, "tSmall": small * 4}
    t["total_bytes"] = sum(t.values())
    ubFloats = (2 * n * n + n + m1Floats) if n <= 50 else (n * n + aRows * n + n + m1Floats)
    t["guard_bytes"] = ubFloats * 4 + iFloats * 4
    t["USABLE"] = 188416
    t["guard_pass"] = t["guard_bytes"] <= 188416
    t["actual_pass"] = t["total_bytes"] <= 188416
    t["bkt_used_floats_backtransform"] = 2 * (16 * n) + 2 * n      # L2538-2540
    t["bkt_declared_floats"] = bkt
    t["bkt_tight"] = t["bkt_used_floats_backtransform"] <= bkt
    t["bkt_used_floats_tridiag"] = 2 * (n - 1)                     # L2400 raw[0..2*act)
    return t


def safe200_layout(n):
    """复刻 variants/safe200/op_kernel/linalg_eigh.cpp L2843-2868（按 batch 切片）。"""
    P = 0
    seg = {}
    seg["AB"] = P; P += n * n
    seg["ZB"] = P; P += n * n
    seg["VB"] = P; P += n * n
    for name, size in (("DB", n + 2), ("EB", n + 2), ("TB2", n + 2), ("CB", n + 2), ("SBt", n + 2)):
        seg[name] = P
        P += size
    seg["QL"] = P; P += n * n + 8
    seg["TMP"] = P; P += n * n + 8
    seg["DLM"] = P; P += 2 * n + 60
    seg["WB"] = P; P += n + 2
    seg["Z1"] = P; P += n + 2
    seg["S"] = P; P += n * n + 8
    for name in ("SC1", "SC2", "SC3"):
        seg[name] = P
        P += n + 2
    tf_slots = 6 * n * n + 12 * n + 128                          # EighGmTfSlots
    slice_floats = ((2 * tf_slots + n * n + 127) // 128) * 128   # EighGmSliceFloats
    gmQ = 2 * tf_slots
    return {
        "n": n,
        "P_slots": P,
        "tf_slots": tf_slots,
        "slot_headroom": tf_slots - P,
        "gmQ_float": gmQ,
        "gmQ_end_float": gmQ + n * n,
        "slice_floats": slice_floats,
        "slice_bytes": slice_floats * 4,
        "gmQ_headroom_floats": slice_floats - (gmQ + n * n),
        "gmQ_ok": gmQ + n * n <= slice_floats,
    }


def safe200_ub(n):
    aUb = n * n if n <= 50 else n
    qUb = n * n if n <= 50 else n
    m1 = (6 * n * n + 10 * n + 16) if n <= 25 else ((12 * n * n + 24 * n + 208) if n <= 50 else 8)
    iF = 6 * (n + 8) if n <= 256 else 8
    t = {"tA": aUb * 4, "tQ": qUb * 4, "tw": n * 4, "tM1": m1 * 4, "tI": iF * 4}
    t["total_bytes"] = sum(t.values())
    t["guard_bytes"] = (aUb + qUb + n + m1) * 4 + iF * 4
    t["USABLE"] = 188416
    t["guard_pass"] = t["guard_bytes"] <= 188416
    t["actual_pass"] = t["total_bytes"] <= 188416
    return t


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "layout-audit.json"
    res = {"N200OPT": {}, "safe200": {}}
    for n in (129, 160, 200):
        res["N200OPT"][str(n)] = {"layout": n200opt_layout(n), "ub": n200opt_ub(n)}
        res["safe200"][str(n)] = {"layout": safe200_layout(n), "ub": safe200_ub(n)}
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    for k, v in res["N200OPT"].items():
        L, U = v["layout"], v["ub"]
        print(f"[N200OPT n={k}] P={L['P_slots']}slots sSize={L['sSize_slots']}slots "
              f"slice={L['slice_bytes']}B Q_end={L['q_end_used_float']} q_ok={L['q_ok']} "
              f"ZBT_end(used)={L['zbt_end_used_float']} zbt_ok={L['zbt_ok']} "
              f"overflow={L['zbt_overflow_floats']}floats={L['zbt_overflow_bytes']}B/core "
              f"UB_actual={U['total_bytes']}B guard={U['guard_bytes']}B actual_pass={U['actual_pass']}")
    for k, v in res["safe200"].items():
        L, U = v["layout"], v["ub"]
        print(f"[safe200  n={k}] P={L['P_slots']}slots tf_slots={L['tf_slots']} headroom={L['slot_headroom']}slots "
              f"gmQ_end={L['gmQ_end_float']} slice={L['slice_floats']}floats({L['slice_bytes']}B) "
              f"gmQ_ok={L['gmQ_ok']} UB_actual={U['total_bytes']}B guard={U['guard_bytes']}B actual_pass={U['actual_pass']}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
