#!/usr/bin/env python3
"""§4.1 / §4.4 两张汇总表按 logs/grid60.json 精确重建；并把正文里引用过的倍数区间改成实测区间。"""
import io
import json

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
JS = r"D:\cann2026\ref\research\w571y_hostsim\logs\grid60.json"
NS = [15, 16, 50, 64, 200, 256]

rows = json.load(io.open(JS, encoding="utf-8"))
by = {n: [r for r in rows if r["n"] == n] for n in NS}


def rng(v, fmt="%d"):
    a, b = min(v), max(v)
    return (fmt % a) if a == b else ((fmt + " ~ " + fmt) % (a, b))


def ratio_rng(tag, key, fmt="%.3f"):
    out = []
    for n in NS:
        g = by[n]
        out.append((n, min(y[key] / x[key] for x, y in zip((r["orig"] for r in g), (r["B"] for r in g))),
                    max(y[key] / x[key] for x, y in zip((r["orig"] for r in g), (r["B"] for r in g)))))
    return out


print("实测倍数区间（B/orig，60 格逐格取 min/max）:")
for key in ("vecOps", "est", "ub_bytes"):
    rr = ratio_rng("x", key)
    print("  %-8s " % key + "  ".join("%d:%.3f~%.3f" % (n, a, b) for n, a, b in rr))
    lo = min(a for _, a, _ in rr if _ <= 64)
    print("      n<=64 合计 %.3f ~ %.3f" % (min(a for n, a, _ in rr if n <= 64),
                                            max(b for n, _, b in rr if n <= 64)))

# ---- §4.1 ----
H1 = "| n | occ② orig | occ② B | max occ③ orig → B | vecOps B/orig | est B/orig | UB B/orig | 中位 µs orig → B（仅序数） |"
t41 = [H1, "|---:|---|---|---|---:|---:|---:|---|"]
for n in NS:
    g = by[n]
    o = [r["orig"] for r in g]
    b = [r["B"] for r in g]
    oo = [x["o_orth"] for x in o]
    bo = [x["o_orth"] for x in b]
    vr = [y["vecOps"] / x["vecOps"] for x, y in zip(o, b)]
    er = [y["est"] / x["est"] for x, y in zip(o, b)]
    ur = [y["ub_bytes"] / x["ub_bytes"] for x, y in zip(o, b)]
    t41.append("| %d | %.4f ~ %.4f | %.4f ~ %.4f | %.5f → %.5f | %.2f~%.2f | %.2f~%.2f | %.3f | %s → %s |" % (
        n, min(oo), max(oo), min(bo), max(bo),
        max(x["o_recon"] for x in o), max(x["o_recon"] for x in b),
        min(vr), max(vr), min(er), max(er), min(ur),
        rng([round(x["umed"]) for x in o]), rng([round(x["umed"]) for x in b])))

# ---- §4.4 ----
H4 = "| n | vecOps orig → B | est orig → B | UB B | hostsim 中位 µs orig → B |"
t44 = [H4, "|---:|---|---|---|---|"]
for n in NS:
    g = by[n]
    o = [r["orig"] for r in g]
    b = [r["B"] for r in g]
    vr = [y["vecOps"] / x["vecOps"] for x, y in zip(o, b)]
    er = [y["est"] / x["est"] for x, y in zip(o, b)]
    t44.append("| %d | %s（×%.2f~%.2f） | %s（×%.2f~%.2f） | %s → %s | %s → %s |" % (
        n, rng([x["vecOps"] for x in o]), min(vr), max(vr),
        rng([x["est"] for x in o]), min(er), max(er),
        rng([x["ub_bytes"] for x in o]), rng([x["ub_bytes"] for x in b]),
        rng([round(x["umed"]) for x in o]), rng([round(x["umed"]) for x in b])))

t = io.open(MD, encoding="utf-8").read()


def replace_block(text, header, new_lines):
    lines = text.split("\n")
    hits = [k for k, l in enumerate(lines) if l.startswith(header)]
    assert len(hits) == 1, (len(hits), header[:50])
    i = hits[0]
    j = i
    while j < len(lines) and lines[j].startswith("|"):
        j += 1
    old = lines[i:j]
    lines[i:j] = new_lines
    return "\n".join(lines), old


t, o41 = replace_block(t, H1, t41)
t, o44 = replace_block(t, H4, t44)

io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print()
print("§4.1 旧 %d 行 -> 新 %d 行；§4.4 旧 %d 行 -> 新 %d 行" % (len(o41), len(t41), len(o44), len(t44)))
for a in t41:
    print("  " + a)
print()
for a in t44:
    print("  " + a)
