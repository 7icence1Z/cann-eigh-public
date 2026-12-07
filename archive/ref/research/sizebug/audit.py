#!/usr/bin/env python3
"""逐条核对报告里引用过的每一个实测数字（对不上就报错）。"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
R = json.loads((HERE / "logs" / "scan_1_512.json").read_text(encoding="utf-8"))
C = json.loads((HERE / "logs" / "cluster_scan.json").read_text(encoding="utf-8"))
G = json.loads((HERE / "logs" / "garbage_probe.json").read_text(encoding="utf-8"))
H = json.loads((HERE / "logs" / "host_compare.json").read_text(encoding="utf-8"))


def cell(n, u):
    return [r for r in R if r["n"] == n and r["u"] == u][0]


def ccell(n, u, fam):
    return [r for r in C if r["n"] == n and r["u"] == u and r["fam"] == fam][0]


bad = []


def chk(label, got, want, tol=0.006):
    if isinstance(want, (list, tuple)):
        ok = list(got) == list(want)
    elif isinstance(want, (int, str)):
        ok = got == want
    else:
        ok = abs(float(got) - float(want)) <= tol * max(1.0, abs(float(want)))
    print(("OK  " if ok else "FAIL") + " %-46s got=%s want=%s" % (label, got, want))
    if not ok:
        bad.append(label)


# --- §3-B1 表 ---
for n, a, b, c in [(24, 7692, 0.0204, 1.703e4), (40, 7420, 0.0263, 1.464e4),
                   (56, 7856, 0.0338, 1.598e4)]:
    d = cell(n, 0)["orig"]
    chk("orig n=%d L lam" % n, round(d["lam_occ"]), a)
    chk("orig n=%d L orth" % n, round(d["orth_occ"], 4), b)
    chk("orig n=%d L recon" % n, float("%.4g" % d["recon_occ"]), c)
for n, a, b, c in [(24, 0.0047, 0.0181, 0.0047), (40, 0.0062, 0.0255, 0.0058),
                   (56, 0.0206, 0.0344, 0.0060)]:
    d = cell(n, 0)["FIXM"]
    chk("FIXM n=%d L lam" % n, round(d["lam_occ"], 4), a)
    chk("FIXM n=%d L orth" % n, round(d["orth_occ"], 4), b)
    chk("FIXM n=%d L recon" % n, round(d["recon_occ"], 4), c)
    e = cell(n, 1)["orig"]
    chk("orig n=%d U lam==FIXM-L" % n, round(e["lam_occ"], 4), a)
    chk("orig n=%d U orth==FIXM-L" % n, round(e["orth_occ"], 4), b)
    chk("orig n=%d U recon==FIXM-L" % n, round(e["recon_occ"], 4), c)

# --- §7 余量极值（n<=256，排除 3 格 B1）---
sub = [r for r in R if r["n"] <= 256 and not (r["u"] == 0 and r["n"] in (24, 40, 56))]
for t in ("orig", "FIXM", "FIXMA"):
    w1 = max(sub, key=lambda r: r[t]["lam_occ"])
    w2 = max(sub, key=lambda r: r[t]["orth_occ"])
    w3 = max(sub, key=lambda r: r[t]["recon_occ"])
    print("  %-5s max lam %.4g @n=%d | max orth %.4g @n=%d | max recon %.4g @n=%d"
          % (t, w1[t]["lam_occ"], w1["n"], w2[t]["orth_occ"], w2["n"], w3[t]["recon_occ"], w3["n"]))
o = [r for r in sub if r["orig"]]
w1 = max(o, key=lambda r: r["orig"]["lam_occ"])
w2 = max(o, key=lambda r: r["orig"]["orth_occ"])
w3 = max(o, key=lambda r: r["orig"]["recon_occ"])
chk("max lam occ (n<=256)", round(w1["orig"]["lam_occ"], 4), 0.0349)
chk("max lam occ @ n", w1["n"], 62)
chk("max orth occ", round(w2["orig"]["orth_occ"], 3), 0.288)
chk("max orth occ @ n", w2["n"], 200)
chk("max recon occ", round(w3["orig"]["recon_occ"], 4), 0.0277)
chk("max recon occ @ n", w3["n"], 200)

# --- §3-B2 的 random 族 45/51/58 正交变化 ---
for n, a, b in [(45, 0.0472, 0.0294), (51, 0.0329, 0.0316), (58, 0.0421, 0.0366)]:
    for u in (0, 1):
        chk("n=%d u=%d orth orig" % (n, u), round(cell(n, u)["orig"]["orth_occ"], 4), a)
        chk("n=%d u=%d orth FIXMA" % (n, u), round(cell(n, u)["FIXMA"]["orth_occ"], 4), b)

# --- §3-B3 n=65..71 ---
for k, t in (("lam", "lam_occ"), ("orth", "orth_occ"), ("recon", "recon_occ")):
    S = [r for r in R if 65 <= r["n"] <= 71]
    w = max(S, key=lambda r: r["orig"][t])
    print("  65..71 worst %-5s %.4g @n=%d u=%d" % (k, w["orig"][t], w["n"], w["u"]))
chk("65..71 worst lam", round(max(r["orig"]["lam_occ"] for r in R if 65 <= r["n"] <= 71), 4), 0.0168)
chk("65..71 worst orth", round(max(r["orig"]["orth_occ"] for r in R if 65 <= r["n"] <= 71), 3), 0.093)
chk("65..71 worst recon", round(max(r["orig"]["recon_occ"] for r in R if 65 <= r["n"] <= 71), 4), 0.0136)

# --- §3-B4 / B5 ---
for n in (72, 80, 128, 136, 200):
    chk("n2Ub n=%d orth" % n, round(cell(n, 0)["orig"]["orth_occ"], 3),
        {72: 0.103, 80: 0.119, 128: 0.185, 136: 0.194, 200: 0.288}[n])
chk("n=199 orth", round(cell(199, 0)["orig"]["orth_occ"], 3), 0.195)
chk("n=201 orth", round(cell(201, 0)["orig"]["orth_occ"], 3), 0.178)
chk("n=256 orth", round(cell(256, 0)["orig"]["orth_occ"], 3), 0.222)
S = [r for r in R if 201 <= r["n"] <= 256]
chk("201..256 worst lam", round(max(r["orig"]["lam_occ"] for r in S), 4), 0.0329)
chk("201..256 worst recon", round(max(r["orig"]["recon_occ"] for r in S), 4), 0.0156)

# --- §3-B2 簇谱极值 ---
cl = [r for r in C if r["fam"] == "clu2" and r.get("kmax_ref") is not None]
for t in ("orig", "FIXM", "FIXMA"):
    f = [r for r in cl if r.get(t, {}).get("fail")]
    print("  clu2 %-5s FAIL=%d" % (t, len(f)))
chk("clu2 orig FAIL", len([r for r in cl if r.get("orig", {}).get("fail")]), 27)
chk("clu2 FIXM FAIL", len([r for r in cl if r.get("FIXM", {}).get("fail")]), 26)
chk("clu2 FIXMA FAIL", len([r for r in cl if r.get("FIXMA", {}).get("fail")]), 0)
chk("clu2 n=24 u=0 FIXM orth", round(ccell(24, 0, "clu2")["FIXM"]["orth_occ"]), 93)
chk("clu2 n=39 u=0 FIXM orth", round(ccell(39, 0, "clu2")["FIXM"]["orth_occ"], 1), 15.3)
chk("clu2 n=48 u=0 FIXM orth", round(ccell(48, 0, "clu2")["FIXM"]["orth_occ"], 2), 9.92)
chk("clu2 n=29 u=0 FIXM orth", round(ccell(29, 0, "clu2")["FIXM"]["orth_occ"], 2), 7.81)
f = [r for r in cl if r.get("FIXM", {}).get("fail")]
chk("clu2 FIXM max lam", round(max(r["FIXM"]["lam_occ"] for r in f), 4), 0.0111)
chk("clu2 FIXM max recon", round(max(r["FIXM"]["recon_occ"] for r in f), 2), 20.7)
chk("clu2 FIXM max orth", round(max(r["FIXM"]["orth_occ"] for r in f)), 93)
for r in f:
    chk("clu2 FAIL n=%d u=%d kmax_ref" % (r["n"], r["u"]), r["kmax_ref"], 2)
chk("clu2 FIXM FAIL n-set", sorted({r["n"] for r in f}),
    [6, 8, 24, 28, 29, 32, 39, 46, 47, 48, 50, 55, 56])
o = [r for r in cl if r.get("orig", {}).get("fail")]
chk("clu2 orig FAIL n-set", sorted({r["n"] for r in o}),
    [6, 8, 24, 28, 29, 32, 39, 40, 46, 47, 48, 50, 55, 56])
cl3 = [r for r in C if r["fam"] == "cluster" and r.get("kmax_ref") is not None]
for t in ("orig", "FIXM", "FIXMA"):
    chk("cluster %s FAIL" % t, len([r for r in cl3 if r.get(t, {}).get("fail")]),
        {"orig": 3, "FIXM": 0, "FIXMA": 0}[t])

# --- §7-P1 毒三角 ---
chk("garbage cells", len(G), 72)
chk("garbage poisoned", sorted((r["n"], r["u"], r["poison"]) for r in G if r.get("fail")),
    [(24, 0, "big"), (24, 0, "nan"), (40, 0, "big"), (40, 0, "nan"),
     (56, 0, "big"), (56, 0, "nan")])

# --- §7-L2 host 对比 ---
chk("host cells", len(H), 30)
chk("host verdict diffs", [r.get("n") for r in H if r.get("verdict_diff")], [])
chk("host bitwise diffs", [r.get("n") for r in H if r.get("bits_diff")], [])

# --- 全局计数 ---
for t, want in (("orig", 515), ("FIXM", 512), ("FIXMA", 512)):
    chk("total FAIL %s" % t, len([r for r in R if r.get(t, {}).get("fail")]), want)
chk("n>=257 all fail", all(r["orig"]["fail"] for r in R if r["n"] >= 257), True)
chk("n>=257 ub==0", all(r["orig"]["ub"] == 0 for r in R if r["n"] >= 257), True)
chk("n<=256 pass count (orig)", 512 - len([r for r in R if r["n"] <= 256 and r["orig"]["fail"]]), 509)
chk("n=1 occ", (cell(1, 0)["orig"]["lam_occ"], cell(1, 0)["orig"]["orth_occ"],
                cell(1, 0)["orig"]["recon_occ"]), (0.0, 0.0, 0.0))
chk("W diff cells FIXM", len([r for r in R if r["orig"].get("hW") != r["FIXM"].get("hW")]), 3)
chk("V diff cells FIXM", len([r for r in R if r["orig"].get("hV") != r["FIXM"].get("hV")]), 3)
chk("W diff cells FIXMA", len([r for r in R if r["orig"].get("hW") != r["FIXMA"].get("hW")]), 3)
chk("V diff cells FIXMA", len([r for r in R if r["orig"].get("hV") != r["FIXMA"].get("hV")]), 9)
chk("W diff FIXM vs FIXMA", len([r for r in R if r["FIXM"].get("hW") != r["FIXMA"].get("hW")]), 0)
chk("V diff FIXM vs FIXMA n-set", sorted({r["n"] for r in R if r["FIXM"].get("hV") != r["FIXMA"].get("hV")}),
    [45, 51, 58])
chk("n>=65 hW all same", all(r["orig"].get("hW") == r["FIXM"].get("hW") == r["FIXMA"].get("hW")
                             and r["orig"].get("hV") == r["FIXM"].get("hV") == r["FIXMA"].get("hV")
                             for r in R if r["n"] >= 65), True)
chk("n>=59 hV all same", all(r["orig"].get("hV") == r["FIXM"].get("hV") == r["FIXMA"].get("hV")
                             for r in R if r["n"] >= 59), True)
print()
print("== 未通过项:", bad if bad else "无 ==")
