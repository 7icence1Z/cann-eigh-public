#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cann_search.py — CANN 探索树知识库检索（入口协议用）

用法：
  python3 ~/go/cann-kb/cann_search.py "n=200 为什么整批 Fail" --budget 2400
  python3 ~/go/cann-kb/cann_search.py "共享账号 tile 技术" --campaign shared -k 8
  python3 ~/go/cann-kb/cann_search.py --brief          # 全局三行概览

输出：Markdown，按「已知 / 已排除 / 相邻（1-hop）」三组，受预算约束。
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter

KB = os.path.expanduser("~/go/cann-kb/kb.json")
CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text):
    text = str(text).lower()
    toks = [m.group(0) for m in re.finditer(r"[a-z_][a-z0-9_.:/+-]{1,}|[0-9]+(?:\.[0-9]+)?", text)]
    cjk = "".join(CJK.findall(text))
    toks += [cjk[i:i + 2] for i in range(max(0, len(cjk) - 1))]
    return toks


def encode(query, idf):
    tf = Counter(tokenize(query))
    v = {t: (1.0 + math.log(n)) * idf.get(t, 1.0) for t, n in tf.items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / norm for t, x in v.items()}


def cos(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


def fmt_card(c, kb, budget_left):
    refs = c.get("refs") or []
    ref_s = ", ".join("%s:%s" % (r.get("file", ""), r.get("line", "")) for r in refs[:2])
    line = "- **`%s`** %s\n  - %s | %s%s%s" % (
        c.get("node_id"), c.get("claim", ""),
        c.get("campaign"), c.get("kind"),
        (" | strength=" + str(c.get("strength"))) if c.get("strength") else "",
        ("\n  - refs: " + ref_s) if ref_s else "")
    if c.get("transfer"):
        line += "\n  - transfer: " + json.dumps(c["transfer"], ensure_ascii=False)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*", help="查询文本")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--budget", type=int, default=2400)
    ap.add_argument("--campaign", default="")
    ap.add_argument("--brief", action="store_true")
    args = ap.parse_args()

    kb = json.load(open(KB, encoding="utf-8"))
    cards = kb["cards"]
    if args.brief or not args.query:
        by = Counter(c.get("campaign") for c in cards)
        st = Counter(c.get("status") for c in cards)
        print("# CANN 知识库概览\n")
        print("## 已知（observed %d）" % st.get("observed", 0))
        top = [c for c in cards if c.get("status") == "observed"][:5]
        for c in top:
            print(fmt_card(c, kb, 0))
        print("\n## 已排除（refuted %d）" % st.get("refuted", 0))
        for c in [c for c in cards if c.get("status") == "refuted"][:5]:
            print(fmt_card(c, kb, 0))
        print("\n## 分布\n")
        print("- campaign: " + json.dumps(dict(by), ensure_ascii=False))
        print("- 卡片总数: %d | 边: %d" % (len(cards), len(kb.get("edges") or [])))
        return

    q = " ".join(args.query)
    qv = encode(q, kb["idf"])
    scored = []
    for i, c in enumerate(cards):
        if args.campaign and c.get("campaign") != args.campaign:
            continue
        s = cos(qv, kb["vectors"][i])
        if s > 0.01:
            scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    top = scored[:args.k]

    observed = [x for x in top if x[1].get("status") == "observed"
                and x[1].get("strength") != "weak"
                and not re.search(r"待验证|未测|未知|unknown", x[1].get("claim", ""))][:3]
    refuted = [x for x in top if x[1].get("status") == "refuted"][:3]
    others = [x for x in top if x[1].get("status") not in ("observed", "refuted")
              or x[1].get("strength") == "weak"
              or re.search(r"待验证|未测|未知|unknown", x[1].get("claim", ""))][:3]

    # 1-hop 邻居
    ids = {c.get("node_id") for _, c in top}
    neigh = []
    for nid in ids:
        for e in (kb.get("adj") or {}).get(nid, [])[:3]:
            if e["to"] not in ids:
                neigh.append((nid, e))
    neigh = neigh[:4]

    out = []
    used = 0
    def emit(block):
        nonlocal used
        if used + len(block) > args.budget:
            return False
        out.append(block)
        used += len(block)
        return True

    emit("# 查询：%s\n" % q)
    emit("\n## 已知（可依赖）\n")
    for s, c in observed:
        if not emit(fmt_card(c, kb, 0) + "\n"):
            break
    if not observed:
        emit("- （无高置信命中）\n")
    emit("\n## 已排除（24h 内不要再试）\n")
    for s, c in refuted:
        if not emit(fmt_card(c, kb, 0) + "\n"):
            break
    if not refuted:
        emit("- （无）\n")
    if others:
        emit("\n## 未测 / 待验证\n")
        for s, c in others:
            if not emit(fmt_card(c, kb, 0) + "\n"):
                break
    if neigh:
        emit("\n## 相邻（1-hop，供展开）\n")
        for src, e in neigh:
            block = "- `%s` -[%s]-> `%s`：%s\n" % (src, e["kind"], e["to"], e.get("reason", "")[:80])
            if not emit(block):
                break
    print("".join(out))


if __name__ == "__main__":
    main()
