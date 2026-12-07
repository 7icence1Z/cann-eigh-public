#!/usr/bin/env python3
"""把 scan_1_512.json 变成报告用的 markdown 片段。"""
import json
import sys
from pathlib import Path

import sb

OUT = sb.HERE / "logs"
V = ["orig", "FIXM", "FIXMA"]


def fmt(x):
    if x is None:
        return "—"
    if x == 0:
        return "0"
    if x < 0.001:
        return "%.1e" % x
    if x < 0.1:
        return "%.3f" % x
    if x < 10:
        return "%.2f" % x
    if x < 1000:
        return "%.1f" % x
    return "%.2e" % x


def cell(d, bold_if_fail=True):
    if d.get("fail") is None:
        return "— | — | — | —"
    o = "**%s**" % fmt(d["lam_occ"]) if (d["fail"] and bold_if_fail) else fmt(d["lam_occ"])
    p = "**%s**" % fmt(d["orth_occ"]) if (d["fail"] and bold_if_fail) else fmt(d["orth_occ"])
    r = "**%s**" % fmt(d["recon_occ"]) if (d["fail"] and bold_if_fail) else fmt(d["recon_occ"])
    if d.get("wzero"):
        v = "**FAIL(空)**"
    else:
        v = "**FAIL**" if d["fail"] else "pass"
    return "%s | %s | %s | %s" % (o, p, r, v)


def main():
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _main()
    old = buf.getvalue()
    (OUT / "analyze.txt").write_text(old, encoding="utf-8")
    return 0


def _main():
    recs = json.loads((OUT / "scan_1_512.json").read_text(encoding="utf-8"))
    R = {(r["n"], r["u"]): r for r in recs}
    lines = []
    blocks = [(1, 64, "n ∈ [1,64]（aLine 全 UB 单 tile）"),
              (65, 200, "n ∈ [65,200]（n2Ub 17 个 / GM-D&C 其余）"),
              (201, 256, "n ∈ [201,256]（GM-D&C）"),
              (257, 512, "n ∈ [257,512]（:7235 / :7244 结构返回）")]
    for lo, hi, title in blocks:
        lines.append("### 1.%s `n ∈ [%d, %d]` —— %s\n" % (
            {1: "1", 65: "2", 201: "3", 257: "4"}[lo], lo, hi, title))
        lines.append("| n | uplo | 判据① 占用 λ | 判据② 占用 ‖VᵀV−I‖ | 判据③ 占用 recon | 判定 |")
        lines.append("|---:|:---:|---:|---:|---:|:---|")
        for n in range(lo, hi + 1):
            for u in (0, 1):
                r = R[(n, u)]
                lines.append("| %d | %s | %s |" % (n, "'L'" if u == 0 else "'U'", cell(r["orig"])))
        lines.append("")
    (OUT / "table1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # ---- 汇总 ----
    fails = {t: sorted({(r["n"], r["u"]) for r in recs if r[t].get("fail")}) for t in V}
    print("== FAIL counts ==")
    for t in V:
        ns = sorted({n for n, u in fails[t]})
        print("%-5s cells=%d  n=%s" % (t, len(fails[t]), ns))
    print()
    print("== orig FAIL 明细（含 FIXM/FIXMA 同格）==")
    for n, u in fails["orig"]:
        r = R[(n, u)]
        s = "n=%-4d u=%d " % (n, u)
        for t in V:
            d = r[t]
            s += "| %-5s %-7s lam=%-9s orth=%-9s rec=%-9s " % (
                t, "FAIL" if d.get("fail") else "pass", fmt(d.get("lam_occ")),
                fmt(d.get("orth_occ")), fmt(d.get("recon_occ")))
        print(s)
    print()
    print("== uplo 不对称（orig, 只统计 n<=256）==")
    onlyL = [(n) for n in range(1, 257) if R[(n, 0)]["orig"].get("fail") and not R[(n, 1)]["orig"].get("fail")]
    onlyU = [(n) for n in range(1, 257) if R[(n, 1)]["orig"].get("fail") and not R[(n, 0)]["orig"].get("fail")]
    both = [(n) for n in range(1, 257) if R[(n, 1)]["orig"].get("fail") and R[(n, 0)]["orig"].get("fail")]
    print("onlyL=%s (%d)  onlyU=%s (%d)  both=%s (%d)" % (onlyL, len(onlyL), onlyU, len(onlyU), both, len(both)))

    print()
    print("== 逐位对比（orig vs FIXM / FIXMA），只在 u=1 与 pas 格上统计 ==")
    for t in ("FIXM", "FIXMA"):
        dW = [r["n"] for r in recs if not r.get("same_W_" + t)]
        dV = [r["n"] for r in recs if not r.get("same_V_" + t)]
        print("%-5s W 不同: %s    V 不同: %s" % (t, sorted(set(dW)), sorted(set(dV))))
    print()
    print("== n>256 抽样 ==")
    for n in (257, 300, 384, 511, 512):
        for u in (0, 1):
            d = R[(n, u)]["orig"]
            print("n=%-4d u=%d ub=%-6s wzero=%s vzero=%s lam=%-8s orth=%-8s rec=%-8s" %
                  (n, u, d.get("ub"), d.get("wzero"), d.get("vzero"),
                   fmt(d.get("lam_occ")), fmt(d.get("orth_occ")), fmt(d.get("recon_occ"))))
    allz = all(R[(n, u)]["orig"].get("wzero") for n in range(257, 513) for u in (0, 1))
    allub = all(R[(n, u)]["orig"].get("ub") == 0 for n in range(257, 513) for u in (0, 1))
    print("257..512 全 W==0: %s ; 全 ub==0: %s" % (allz, allub))
    print("256 边界: n=256 ub=%s 判=%s ; n=257 ub=%s" %
          (R[(256, 0)]["orig"].get("ub"), R[(256, 0)]["orig"].get("fail"),
           R[(257, 0)]["orig"].get("ub")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
