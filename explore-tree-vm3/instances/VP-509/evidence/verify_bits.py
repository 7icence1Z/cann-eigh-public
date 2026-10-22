#!/usr/bin/env python3
# VP-509 · J2 bit 级断言（读 /tmp/vm3-VP-509-dump 下 repro.sh 生成的 dump）
#
# 判据：
#   (1) solution: 与参考基线（V228 去置 0）相比，逐位不同的下标集合必须 ⊆ {nk-1}
#   (2) solution[nk-1] 必须 bit 精确等于 f32( ref[nk-1] * f32(kLastScale) )
#       注意：kLastScale 是 C++ `float` 常量，必须先把系数舍入到 float32 再乘；
#             直接用 python double 0.9/1.1 会产生 1 ULP 比较误差（非 kernel 误差）。
#   (3) residuals: 逐位不同下标集合必须 ⊆ {最后 batch 的 c=k-1}（kernel 由 ubSol 算残差的已知耦合）
import json, pathlib, struct, sys

D = pathlib.Path("/tmp/vm3-VP-509-dump")
COEF = {"s050": 0.5, "s090": 0.9, "s110": 1.1, "s200": 2.0}

def load(p):
    b = pathlib.Path(p).read_bytes()
    return list(struct.unpack("<%df" % (len(b) // 4), b))

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

ok_all = True
report = {"shapes": {}, "verdict": None}
for shape, n, k, batch in (("A", 64, 4, 1), ("B", 32, 4, 1)):
    total = n * k * batch
    idx = total - 1
    ref = load(D / f"sol{shape}_ref.sol.bin")
    gold = load(D / f"sol{shape}_ref.gold.bin")
    rref = load(D / f"sol{shape}_ref.res.bin")
    rb = [bits(x) for x in ref]
    print(f"=== shape {shape}: n={n} k={k} batch={batch} total={total} idx_nk1={idx}")
    print(f"    ref[nk-1] = {ref[idx]!r} bits=0x{bits(ref[idx]):08x} | golden[nk-1] = {gold[idx]!r}")
    entry = {"n": n, "k": k, "batch": batch, "total": total, "idx_nk1": idx,
             "ref_nk1": ref[idx], "ref_nk1_bits": f"0x{bits(ref[idx]):08x}",
             "golden_nk1": gold[idx], "variants": {}}
    for tag, c in COEF.items():
        v = load(D / f"sol{shape}_{tag}.sol.bin")
        vb = [bits(x) for x in v]
        diff_idx = [i for i in range(total) if rb[i] != vb[i]]
        extra = [i for i in diff_idx if i != idx]
        c32 = f32(c)
        expect = f32(ref[idx] * c32)
        ok_other = (extra == [])
        ok_nk1 = (vb[idx] == bits(expect))
        rv = [bits(x) for x in load(D / f"sol{shape}_{tag}.res.bin")]
        rdiff = [i for i in range(len(rref)) if bits(rref[i]) != rv[i]]
        allowed_res = {batch * k - 1}
        ok_res = set(rdiff) <= allowed_res
        dbl_expect = f32(ref[idx] * c)   # 仅用于记录 double 系数口径的差异
        print(f"  [{tag}] kLastScale={c}f (float32 值 {c32!r})")
        print(f"    (1) sol 逐位不同 idx={diff_idx} 允许=[{idx}] -> {'PASS' if ok_other else 'FAIL'}"
              f"  (相同 {total-len(diff_idx)}/{total})")
        print(f"    (2) nk-1 got={v[idx]!r} bits=0x{vb[idx]:08x} | expect f32(ref*{c32!r})=0x{bits(expect):08x}"
              f" -> {'PASS' if ok_nk1 else 'FAIL'}")
        if bits(dbl_expect) != bits(expect):
            print(f"        [note] 若误用 double 系数 {c}，期望值会变成 0x{bits(dbl_expect):08x}（差 1 ULP）；"
                  f"kernel 实测 0x{vb[idx]:08x} 与 float32 系数口径一致")
        print(f"    (3) res 逐位不同 idx={rdiff} 允许⊆{sorted(allowed_res)} -> {'PASS' if ok_res else 'FAIL'}")
        entry["variants"][tag] = {
            "coef": c, "coef_f32": c32,
            "diff_idx": diff_idx, "only_nk1_diff": ok_other,
            "nk1": v[idx], "nk1_bits": f"0x{vb[idx]:08x}",
            "expect_bits": f"0x{bits(expect):08x}", "nk1_bit_equal": ok_nk1,
            "res_diff_idx": rdiff, "res_ok": ok_res}
        ok_all = ok_all and ok_other and ok_nk1 and ok_res
    report["shapes"][shape] = entry
    print()

report["verdict"] = "PASS" if ok_all else "FAIL"
print(f"[J2-bit] overall = {report['verdict']}")
pathlib.Path("/home/wzh/go/verimode3/instances/VP-509/evidence/j2_bit_summary.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
sys.exit(0 if ok_all else 1)
