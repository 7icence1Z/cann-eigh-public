#!/usr/bin/env python3
"""从 scan_1_512.json 里抠出报告正文需要的那几组数。"""
import json

import sb

OUT = sb.HERE / "logs"
recs = json.loads((OUT / "scan_1_512.json").read_text(encoding="utf-8"))
R = {(r["n"], r["u"]): r for r in recs}
V = ["orig", "FIXM", "FIXMA"]
buf = []


def P(*a):
    buf.append(" ".join(str(x) for x in a))


P("== 1) n=24/40/56 全 6 格 × 3 变体 ==")
for n in (24, 40, 56):
    for u in (0, 1):
        r = R[(n, u)]
        P("n=%d u=%d blocks=%d seed=%d" % (n, u, r["blocks"], r["seed"]))
        for t in V:
            d = r[t]
            P("   %-5s lam=%-10.4g orth=%-10.4g recon=%-10.4g  fail=%s ub=%s" %
              (t, d["lam_occ"], d["orth_occ"], d["recon_occ"], d["fail"], d.get("ub")))
    P("")

P("== 2) 全 1024 格里「非 24/40/56 且 n<=256」的最坏占用（找离门限最近的格）==")
for key, name in (("lam_occ", "①"), ("orth_occ", "②"), ("recon_occ", "③")):
    sel = [r for r in recs if r["n"] <= 256 and r["n"] not in (24, 40, 56)]
    sel.sort(key=lambda r: -r["orig"][key])
    P(" 判据%s 最大的 6 格: " % name +
      "  ".join("n=%d/u%d:%.3g" % (r["n"], r["u"], r["orig"][key]) for r in sel[:6]))
    P(" 判据%s 最小余量(门限 1): %.3g  ⇒ 余量 %.2fx" % (name, sel[0]["orig"][key], 1.0 / sel[0]["orig"][key]))

P("")
P("== 3) FIXMA 与 FIXM 的 V 不同那几格（random 族里真出现了 2-簇）==")
for n in (24, 40, 45, 51, 56, 58):
    for u in (0, 1):
        r = R[(n, u)]
        P("n=%-3d u=%d  W同=%s V同=%s | FIXM orth=%.4g recon=%.4g | FIXMA orth=%.4g recon=%.4g"
          % (n, u, r["same_W_FIXMA"], r["same_V_FIXMA"],
             r["FIXM"]["orth_occ"], r["FIXM"]["recon_occ"], r["FIXMA"]["orth_occ"], r["FIXMA"]["recon_occ"]))

P("")
P("== 4) 按 n 分类统计 orig 的 FAIL（n<=256）==")
cls = {"16 的倍数": [], "8 的倍数非 16": [], "非 8 倍数": []}
for n in range(1, 257):
    if n % 16 == 0:
        c = "16 的倍数"
    elif n % 8 == 0:
        c = "8 的倍数非 16"
    else:
        c = "非 8 倍数"
    f = [u for u in (0, 1) if R[(n, u)]["orig"]["fail"]]
    if f:
        cls[c].append((n, f))
for c, v in cls.items():
    P("  %-12s 覆盖 n 数=%-4d FAIL 格=%s" % (c, len(range(1, 257)) // 3, v))

P("")
P("== 5) n2Ub / GM 分区确认（blocks 字段 + 抽样占用）==")
for n in (64, 65, 71, 72, 79, 80, 128, 136, 199, 200, 201, 208, 256):
    r = R[(n, 0)]
    d = r["orig"]
    P("n=%-4d blocks=%-3d ub=%-8s lam=%-9.3g orth=%-9.3g recon=%-9.3g fail=%s"
      % (n, r["blocks"], d["ub"], d["lam_occ"], d["orth_occ"], d["recon_occ"], d["fail"]))

P("")
P("== 6) 最小/最大 n 的边界格 ==")
for n in (1, 2, 3, 7, 8, 9, 15, 16, 17, 255, 256):
    r = R[(n, 0)]
    P("n=%-4d u=0 ub=%-8s lam=%-9.3g orth=%-9.3g recon=%-9.3g fail=%s" %
      (n, r["orig"].get("ub"), r["orig"]["lam_occ"], r["orig"]["orth_occ"],
       r["orig"]["recon_occ"], r["orig"]["fail"]))

(OUT / "extract.txt").write_text("\n".join(buf) + "\n", encoding="utf-8")
print("ok", len(buf))
