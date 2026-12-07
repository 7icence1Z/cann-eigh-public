#!/usr/bin/env python3
"""把报告里 §2 / §3 / §4.2 三张逐格表按 logs/grid60.json 精确重建并就地覆盖。

手抄行不可信（中间段控制台输出被截断过），一切数字必须来自 JSON。
按文档逆序替换，避免两张同表头互相覆盖。
"""
import io
import json

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
JS = r"D:\cann2026\ref\research\w571y_hostsim\logs\grid60.json"
NS = [15, 16, 50, 64, 200, 256]
FAMS = ["random", "cluster", "tight", "laplacian", "scaled"]

rows = json.load(io.open(JS, encoding="utf-8"))
rows.sort(key=lambda r: (NS.index(r["n"]), FAMS.index(r["fam"]), r["uplo"]))
assert len(rows) == 60


def cell_table(tag):
    out = ["| n | 族 | u | λ 相对误差 | ‖VᵀV−I‖_F | occ② | recon | occ③ | kmax | 判 |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        d = r[tag]
        out.append("| %d | %s | %d | %.2e | %.4e | %.5f | %.3e | %.6f | %d | %s |"
                   % (r["n"], r["fam"], r["uplo"], d["lam"], d["orth"], d["o_orth"],
                      d["recon"], d["o_recon"], d["kmax"], "FAIL" if d["fail"] else "pass"))
    return out


def delta_table():
    out = ["| n | 族 | Δocc② | Δocc③ | ΔvecOps | Δest | 判变化 |",
           "|---:|---|---:|---:|---:|---:|---|"]
    for r in rows:
        o, b = r["orig"], r["B"]
        lab = r["fam"] + ("(1)" if r["uplo"] else "")
        chg = "无" if o["fail"] == b["fail"] else "有"
        out.append("| %d | %s | %+.6f | %+.6f | %+d | %+d | %s |"
                   % (r["n"], lab, b["o_orth"] - o["o_orth"], b["o_recon"] - o["o_recon"],
                      b["vecOps"] - o["vecOps"], b["est"] - o["est"], chg))
    return out


def replace_block(text, header, new_lines, which):
    lines = text.split("\n")
    hits = [k for k, l in enumerate(lines) if l.startswith(header)]
    if len(hits) <= which:
        raise SystemExit("表头出现 %d 次，取不到第 %d 个: %s" % (len(hits), which, header))
    i = hits[which]
    j = i
    while j < len(lines) and lines[j].startswith("|"):
        j += 1
    old = lines[i:j]
    lines[i:j] = new_lines
    return "\n".join(lines), old


text = io.open(MD, encoding="utf-8").read()
before = len(text.encode("utf-8"))
H = "| n | 族 | u | λ 相对误差 | ‖VᵀV−I‖_F | occ② | recon | occ③ | kmax | 判 |"
H2 = "| n | 族 | Δocc② | Δocc③ | ΔvecOps | Δest | 判变化 |"

text, old4 = replace_block(text, H2, delta_table(), 0)
text, old3 = replace_block(text, H, cell_table("B"), 1)
text, old2 = replace_block(text, H, cell_table("orig"), 0)
io.open(MD, "w", encoding="utf-8", newline="\n").write(text)

for name, old, new in (("§2", old2, cell_table("orig")), ("§3", old3, cell_table("B")),
                       ("§4.2", old4, delta_table())):
    same = sum(1 for a, b in zip(old, new) if a == b)
    print("== %s：旧 %d 行 / 新 %d 行，逐行相同 %d" % (name, len(old), len(new), same))
    shown = 0
    for a, b in zip(old, new):
        if a != b:
            print("   旧 " + a)
            print("   新 " + b)
            shown += 1
            if shown >= 60:
                print("   …")
                break
print("文档字节", before, "->", len(text.encode("utf-8")))
