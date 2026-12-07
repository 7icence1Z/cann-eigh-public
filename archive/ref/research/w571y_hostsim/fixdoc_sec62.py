#!/usr/bin/env python3
"""§6.2 的逐位实测块按 logs/fixA_on_B.json 重建；并修两处措辞。"""
import io
import json

MD = r"D:\cann2026\ref\research\W571y_OPTION_B_VERIFY.md"
JS = r"D:\cann2026\ref\research\w571y_hostsim\logs\fixA_on_B.json"

d = json.load(io.open(JS, encoding="utf-8"))
print("fixA 格数", len(d))

lines = []
for r in d:
    g = "" if r["gap"] is None else " g=%.0e" % r["gap"]
    lines.append("%-4s %-9s%-9s W same (max|d|=%.1f)  V same (max|d|=%.1f)  est %d/%d  vecOps %d/%d"
                 % ("n=%d" % r["n"], r["fam"], g, r["W_maxabs"], r["V_maxabs"],
                    r["eB"], r["eBA"], r["vB"], r["vBA"]))
bad_w = sum(1 for r in d if not r["W_same"])
bad_v = sum(1 for r in d if not r["V_same"])
bad_e = sum(1 for r in d if r["eB"] != r["eBA"] or r["vB"] != r["vBA"])
lines.append("%d 格中：W 位不同 %d 格，V 位不同 %d 格，est/vecOps 不同 %d 格" % (len(d), bad_w, bad_v, bad_e))
block = "```\n" + "\n".join(lines) + "\n```"

t = io.open(MD, encoding="utf-8").read()
i = t.index("```\nn=15  random    W same")
j = t.index("```", i + 3) + 3
old = t[i:j]
t = t[:i] + block + t[j:]


def sub(o, n, expect=1):
    global t
    c = t.count(o)
    assert c == expect, (o[:40], c)
    t = t.replace(o, n)


sub("（最大占用 0.1036 vs 0.1052，都是阈值的 1/10）",
    "（最大占用 0.1036 vs 0.1052，即阈值的 10.4% / 10.5%，余量约 10 倍）")

sub("""这比"eps=1e-3·谱宽"的 MGS 门限低，但**高于 float32 eigh 的正常工作区间**——`kInvitClusEps = 1e-3` 是按"kmax≥3 才塌"设的，kmax=2 时一条修语句都不发（`:4799 if (kmax >= 3)`），这就是缺口。""",
    """gap=1e-4 相对谱宽是 5e-5，**已经落进内核自己定义的簇**（`kInvitClusEps = 1e-3`，即 kmax ≥ 2 就认为"有簇"），但簇内去相关那道闸写的是 `kmax >= 3`（`:4799`）—— **"算出了簇"和"修这个簇"用了两个不同门槛，这就是缺口**：kmax=2 的簇被识别出来、又原样放行。""")

io.open(MD, "w", encoding="utf-8", newline="\n").write(t)
print("---")
print(block)
print("ok", len(t.encode("utf-8")))
