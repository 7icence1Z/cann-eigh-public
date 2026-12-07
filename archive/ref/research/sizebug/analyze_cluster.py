#!/usr/bin/env python3
"""把 cluster_scan.json 汇总成报告片段。"""
import json

import sb

OUT = sb.HERE / "logs"
recs = json.loads((OUT / "cluster_scan.json").read_text(encoding="utf-8"))
V = ["orig", "FIXM", "FIXMA"]
buf = []


def P(*a):
    buf.append(" ".join(str(x) for x in a))


for fam in ("clu2", "cluster"):
    sel = [r for r in recs if r["fam"] == fam]
    P("== 族 %s（%d 格）==" % (fam, len(sel)))
    for t in V:
        f = [r for r in sel if r.get(t, {}).get("fail")]
        P("  %-5s FAIL=%d  n=%s" % (t, len(f), sorted({r["n"] for r in f})))
    P("  kmax_ref 分布: " + str(sorted({int(r.get("kmax_ref") or -1) for r in sel})))
    # 只 L / 只 U / 双
    for t in V:
        onlyL, onlyU, both = [], [], []
        for n in sorted({r["n"] for r in sel}):
            a = [r for r in sel if r["n"] == n and r["u"] == 0][0].get(t, {}).get("fail")
            b = [r for r in sel if r["n"] == n and r["u"] == 1][0].get(t, {}).get("fail")
            if a and b:
                both.append(n)
            elif a:
                onlyL.append(n)
            elif b:
                onlyU.append(n)
        P("  %-5s 只'L'=%s 只'U'=%s 两者=%s" % (t, onlyL, onlyU, both))
    P("")
    P(" 明细（占用; 判据②>1 的格子标 **）:")
    P(" | n | u | kmax_ref | orig ①/②/③ | FIXM ①/②/③ | FIXMA ①/②/③ |")
    P(" |---:|:--:|---:|---|---|---|")

    def g(r, t):
        d = r.get(t, {})
        if d.get("fail") is None:
            return "—"
        s = "%s / %s / %s" % ("%.3g" % d["lam_occ"], "%.3g" % d["orth_occ"],
                              "%.3g" % d["recon_occ"])
        return "**%s**" % s if d.get("fail") else s

    for r in sel:
        P(" | %d | %s | %d | %s | %s | %s |" %
          (r["n"], "'L'" if r["u"] == 0 else "'U'", r.get("kmax_ref", -1),
           g(r, "orig"), g(r, "FIXM"), g(r, "FIXMA")))
    P("")
(OUT / "cluster_summary.md").write_text("\n".join(buf) + "\n", encoding="utf-8")
print("ok", len(buf))
