#!/usr/bin/env python3
"""VP-206 evidence aggregator: inputs.json + qr_vs_backsub.txt + sim_summary.txt.

Pure stdlib (struct/hashlib/json) — no numpy, no network.
"""
import hashlib
import json
import os
import struct

D = "/tmp/vm3-VP-206-dump"
EV = "/home/wzh/go/verimode3/instances/VP-206/evidence"
os.makedirs(EV, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_f32(path, n):
    with open(path, "rb") as f:
        raw = f.read(n * 4)
    return list(struct.unpack("<%df" % n, raw))


def read_meta(path):
    meta = {}
    if not os.path.exists(path):
        return meta
    for line in open(path):
        line = line.strip()
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k] = v
    return meta


def replica_lines(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        for tag in ("[J1]", "[J2]", "[J3]"):
            if line.startswith(tag):
                key = tag + " " + line.split("]", 1)[1].strip().split(" ")[0]
                out.setdefault(key, []).append(line)
    return out


def sim_result(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, errors="replace"):
        if line.startswith("[result]") or line.startswith("[summary]"):
            rows.append(line.rstrip("\n"))
    return rows


shapes = []
for name in sorted(os.listdir(D)):
    if not name.startswith("d_"):
        continue
    dirp = os.path.join(D, name)
    tgt = os.path.join(dirp, "targets.json")
    if not os.path.exists(tgt):
        continue
    meta = read_meta(os.path.join(dirp, "meta.txt"))
    m = int(meta.get("m", 0)); n = int(meta.get("n", 0)); k = int(meta.get("k", 0))
    if not (m and n and k):
        continue
    a_dump = os.path.join(dirp, "A.f32")
    b_dump = os.path.join(dirp, "B.f32")
    a_regen = os.path.join(dirp, "A_regen.f32")
    b_regen = os.path.join(dirp, "B_regen.f32")
    sample_a = read_f32(a_dump, 8) if os.path.exists(a_dump) else []
    sample_b = read_f32(b_dump, 8) if os.path.exists(b_dump) else []
    entry = {
        "tag": name[2:],
        "m": m, "n": n, "k": k, "batch": int(meta.get("batch", 0)),
        "cond": meta.get("cond"), "seed": int(meta.get("seed", 0)),
        "n_times_k": n * k,
        "A_sha256": sha256(a_dump) if os.path.exists(a_dump) else None,
        "B_sha256": sha256(b_dump) if os.path.exists(b_dump) else None,
        "A_regen_sha256": sha256(a_regen) if os.path.exists(a_regen) else None,
        "B_regen_sha256": sha256(b_regen) if os.path.exists(b_regen) else None,
        "A_regen_byte_identical": os.path.exists(a_regen) and sha256(a_dump) == sha256(a_regen),
        "B_regen_byte_identical": os.path.exists(b_regen) and sha256(b_dump) == sha256(b_regen),
        "A_sample_first8": sample_a,
        "B_sample_first8": sample_b,
        "sim_result": sim_result(os.path.join(dirp, "sim.log")),
        "replica": json.load(open(tgt)),
    }
    shapes.append(entry)

inputs = {
    "vp": "VP-206",
    "seed": 20261017,
    "generator": (
        "Lcg: xorshift64 (s ^= s<<13; s ^= s>>7; s ^= s<<17), sym()=2*((next()>>11)/2^53)-1. "
        "MakeMatrix: G(m*n),H(n*n) from rng.sym(); Gram-Schmidt Q1(m*n),Q2(n*n); "
        "A=Q1*diag(s)*Q2^T with s=10^(-log10(cond)*c/(n-1)); B=rng.sym() (m*k). "
        "A/B quantized to f32 before being fed to the kernel (harness lines 217-226)."
    ),
    "generator_source_readonly": "lstsq/local/cpu_sim/cpu_sim_main.cpp:48-165 (verbatim copy in gen_inputs.cpp)",
    "reproduce_cmd": "bash instances/VP-206/evidence/check_inputs.sh  # gen_inputs writes A_regen/B_regen, cmp+sha256 vs dump",
    "kernel_under_test": "lstsq/work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp (W16-V70 normalized-v_hat base, read-only)",
    "cpu_sim_cmd": "bash /tmp/vm3-VP-206-dump/run_dump.sh --m=<m> --n=<n> --k=4 --batch=1 --cores=1 [--cond=<cond>] --dump=<dir>",
    "replica_cmd": "/tmp/vm3-VP-206-dump/replica --dir=<dir> --m=<m> --n=<n> --k=4",
    "shapes": shapes,
}
with open(os.path.join(EV, "inputs.json"), "w") as f:
    json.dump(inputs, f, indent=2, sort_keys=False)

# ---- qr_vs_backsub.txt ----
lines = []
lines.append("VP-206 segmentation: where does the f32 error come from?")
lines.append("kernel base: work/W16-V70-normV (read-only); replica is bit-identical to CPU-sim sol")
lines.append("")
hdr = ("tag", "m", "n", "k", "cond", "e_C(QR C)", "e_Rdiag", "e_x(total)",
       "QR-only(bs64)", "backsub-only(bs32)", "ratio QR/BS", "dominant", "hard_bad", "soft_bad")
lines.append("{:<24} {:>4} {:>4} {:>2} {:>7} {:>11} {:>10} {:>11} {:>13} {:>16} {:>12} {:>8} {:>8} {:>8}".format(*hdr))
for s in shapes:
    r = s["replica"]
    j3 = r.get("j3", {})
    ratio = (j3.get("e_qr_only", 0.0) / j3.get("e_backsub_only", 1.0)) if j3.get("e_backsub_only") else 0.0
    lines.append("{:<24} {:>4} {:>4} {:>2} {:>7} {:>11.3e} {:>10.3e} {:>11.3e} {:>13.3e} {:>16.3e} {:>12.1f} {:>8} {:>8} {:>8}".format(
        s["tag"], s["m"], s["n"], s["k"], str(s["cond"]),
        j3.get("e_C", 0.0), j3.get("e_Rdiag", 0.0), j3.get("e_x_total", 0.0),
        j3.get("e_qr_only", 0.0), j3.get("e_backsub_only", 0.0),
        ratio, j3.get("dominant", "?"), r.get("hard_bad_count", -1), r.get("soft_bad_count", -1)))
lines.append("")
lines.append("e_C       = max relative error of the post-QR right-hand side C (f32 replica vs f64 reference)")
lines.append("e_x       = max relative error of the final solution x (f32 replica vs f64 reference)")
lines.append("QR-only   = f32 C/R lifted to f64, f64 back substitution -> isolates QR-segment error")
lines.append("backsub-only = f64 C/R quantized to f32, f32 back substitution -> isolates back-substitution error")
lines.append("ratio>2 => QR dominates; ratio<0.5 => back substitution dominates")
lines.append("")
lines.append("concentration (is the mismatch pinned to the last back-substitution step i=n-1?)")
for s in shapes:
    c = s["replica"].get("concentration", {})
    lines.append("  {:<24} argmax_i={:<4} n-1={:<4} top8_in_last4={} top8_at_n-1={}".format(
        s["tag"], c.get("argmax_i"), c.get("n_minus_1"),
        c.get("top8_in_last4_rows"), c.get("top8_at_n_minus_1")))
lines.append("")
lines.append("hard mismatch = |x-x64| > 1e-4 + 1e-4*|x64| (contest pr tolerance); soft = rel > 1e-5")
with open(os.path.join(EV, "qr_vs_backsub.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")

# ---- sim_summary.txt ----
out = []
for s in shapes:
    out.append("=== {} (m={} n={} k={} cond={}) ===".format(
        s["tag"], s["m"], s["n"], s["k"], s["cond"]))
    out.extend("  " + x for x in s["sim_result"])
    rep = s["replica"]
    out.append("  J1 replica_vs_sim: " + json.dumps(rep.get("j1_replica_vs_sim")))
    out.append("  J1 qr_bit_mismatch_BT: {}".format(rep.get("j1_qr_bit_mismatch_BT")))
    out.append("  J1 f64_selfcheck: " + json.dumps(rep.get("f64_selfcheck")))
    out.append("  J3: " + json.dumps(rep.get("j3")))
    out.append("  concentration: " + json.dumps(rep.get("concentration")))
    out.append("  hard_bad: {} soft_bad: {}".format(rep.get("hard_bad_count"), rep.get("soft_bad_count")))
    out.append("")
with open(os.path.join(EV, "sim_summary.txt"), "w") as f:
    f.write("\n".join(out) + "\n")

# ---- per-shape targets.json copies ----
for s in shapes:
    src = os.path.join(D, "d_" + s["tag"], "targets.json")
    dst = os.path.join(EV, "targets_" + s["tag"] + ".json")
    with open(src) as f:
        data = f.read()
    with open(dst, "w") as f:
        f.write(data)

print("wrote inputs.json ({} shapes), qr_vs_backsub.txt, sim_summary.txt".format(len(shapes)))
print("inputs.json size =", os.path.getsize(os.path.join(EV, "inputs.json")), "bytes")
