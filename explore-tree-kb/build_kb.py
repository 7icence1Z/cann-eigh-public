#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_kb.py — 把 P1 结论卡 + P2 边 + 夜间回灌层构建成独立检索库

两层输入（不污染 Reasonix 原生记忆索引）：
  L1 静态层：Desktop/CANN探索树-P1/cards.jsonl + P2/edges.jsonl（2026-10-20 编译成果）
  L2 回灌层：~/go/cann-kb/cards-extra.jsonl + edges-extra.jsonl
             （由 ingest_wave.py 从夜间 facts.jsonl / master-<wave>.json 生成）

产出：~/go/cann-kb/kb.json
- cards: 合并后按 node_id 去重（extra 覆盖同名 base 卡）
- edges: P2 + extra，按 (from,to,kind) 去重
- vocab/idf/vectors: 稀疏 TF-IDF 向量（字符 bigram + 英文 token，零依赖）

为什么不进原生记忆索引：150+ 张卡会让每轮系统提示的索引膨胀数倍；
独立 KB 只在需要时检索（kb_brief.py / entry.sh）。

用法：
  python3 build_kb.py                 # 静态层重建（等同旧行为）
  python3 build_kb.py --extra         # 静态 + 回灌层（夜间收尾默认）
  python3 build_kb.py --extra --no-backup
退出码：0 成功 / 2 输入缺失
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DESKTOP = "/mnt/c/Users/汪子恒/Desktop"
# 2026-10-20 桌面归档：探索树 P0–P3 已移入总库，桌面根不再保留副本；
# 这里按「归档位置优先、旧桌面位置兜底」解析，避免下次移动路径后静默失败。
ARCHIVE = os.path.join(DESKTOP, "CANNJudge-总库", "02-资料", "桌面归档-20261020", "探索树")


def _pick(*cands):
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


P1 = _pick(os.path.join(ARCHIVE, "CANN探索树-P1"), os.path.join(DESKTOP, "CANN探索树-P1"))
P2 = _pick(os.path.join(ARCHIVE, "CANN探索树-P2"), os.path.join(DESKTOP, "CANN探索树-P2"))
P3 = _pick(os.path.join(ARCHIVE, "CANN探索树-P3"), os.path.join(DESKTOP, "CANN探索树-P3"))
OUT = os.path.expanduser("~/go/cann-kb")
EXTRA_CARDS = os.path.join(OUT, "cards-extra.jsonl")
EXTRA_EDGES = os.path.join(OUT, "edges-extra.jsonl")

CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text):
    """中文按字符 bigram，英文/数字/标识符按词；与 memory-map 的零依赖口径一致。"""
    text = str(text).lower()
    toks = []
    for m in re.finditer(r"[a-z_][a-z0-9_.:/+-]{1,}|[0-9]+(?:\.[0-9]+)?", text):
        toks.append(m.group(0))
    cjk = "".join(CJK.findall(text))
    for i in range(max(0, len(cjk) - 1)):
        toks.append(cjk[i:i + 2])
    return toks


def card_text(c):
    parts = [c.get("campaign", ""), c.get("kind", ""), c.get("claim", "")]
    parts += [str(x) for x in (c.get("evidence") or [])]
    if c.get("transfer"):
        parts.append(json.dumps(c["transfer"], ensure_ascii=False))
    return " ".join(parts)


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception as exc:  # noqa: BLE001
                print("[build_kb] WARN 跳过坏行 %s: %s" % (path, exc), file=sys.stderr)
    return out


def merge_cards(base, extra):
    """按 node_id 去重：extra 覆盖 base（夜间结论比静态快照新）。无 node_id 的保留在后面。"""
    by_id = {}
    order = []
    for c in base:
        nid = c.get("node_id")
        if nid and nid in by_id:
            by_id[nid] = c
        elif nid:
            by_id[nid] = c
            order.append(nid)
        else:
            order.append(("anon", len(order)))
    for c in extra:
        nid = c.get("node_id")
        if not nid:
            continue
        if nid not in by_id:
            order.append(nid)
        by_id[nid] = c
    out = [by_id[k] for k in order if isinstance(k, str) and k in by_id]
    out += [c for c in base if not c.get("node_id")]
    return out


def merge_edges(base, extra):
    seen, out = set(), []
    for e in base + extra:
        key = (e.get("from"), e.get("to"), e.get("kind"))
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="构建 cann-kb 检索库")
    ap.add_argument("--extra", action="store_true", help="合并夜间回灌层 cards-extra/edges-extra")
    ap.add_argument("--p1", default=P1)
    ap.add_argument("--p2", default=P2)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-backup", action="store_true", help="覆盖 kb.json 前不备份")
    a = ap.parse_args(argv)

    cp = os.path.join(a.p1, "cards.jsonl")
    if not os.path.exists(cp):
        print("[build_kb] 缺静态层 cards.jsonl: %s" % cp, file=sys.stderr)
        return 2
    base_cards = read_jsonl(cp)
    ep = os.path.join(a.p2, "edges.jsonl")
    base_edges = read_jsonl(ep)

    extra_cards, extra_edges = [], []
    if a.extra:
        extra_cards = read_jsonl(os.path.join(a.out, "cards-extra.jsonl"))
        extra_edges = read_jsonl(os.path.join(a.out, "edges-extra.jsonl"))

    cards = merge_cards(base_cards, extra_cards)
    edges = merge_edges(base_edges, extra_edges)

    docs = [tokenize(card_text(c)) for c in cards]
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    N = len(docs)
    idf = {t: math.log((N + 1) / (1 + n)) + 1.0 for t, n in df.items()}

    vectors = []
    for d in docs:
        tf = Counter(d)
        v = {t: (1.0 + math.log(n)) * idf.get(t, 1.0) for t, n in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vectors.append({t: x / norm for t, x in v.items()})

    adj = {}
    for e in edges:
        adj.setdefault(e["from"], []).append({"to": e["to"], "kind": e["kind"], "reason": e.get("reason", "")})
        adj.setdefault(e["to"], []).append({"to": e["from"], "kind": e["kind"], "reason": e.get("reason", ""), "reverse": True})

    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "kb.json")
    if os.path.exists(p) and not a.no_backup:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        bak = "%s.bak-%s" % (p, ts)
        shutil.copy2(p, bak)
        # 只保留最近 3 个备份，避免夜间每波堆积
        olds = sorted([x for x in os.listdir(a.out) if x.startswith("kb.json.bak-")])
        for x in olds[:-3]:
            try:
                os.unlink(os.path.join(a.out, x))
            except OSError:
                pass

    kb = {
        "meta": {
            "cards": len(cards), "edges": len(edges), "idf_terms": len(idf),
            "layers": {"p1": len(base_cards), "p2": len(base_edges),
                       "extra_cards": len(extra_cards), "extra_edges": len(extra_edges),
                       "merged_at": datetime.now().isoformat(timespec="seconds")},
            "source_p1": cp, "source_p2": ep,
            "source_extra_cards": os.path.join(a.out, "cards-extra.jsonl") if a.extra else None,
            "source_extra_edges": os.path.join(a.out, "edges-extra.jsonl") if a.extra else None,
        },
        "cards": cards,
        "edges": edges,
        "adj": adj,
        "idf": idf,
        "vectors": vectors,
    }
    with open(p, "w", encoding="utf-8") as f:
        json.dump(kb, f, ensure_ascii=False)
    print(json.dumps({"out": p, "bytes": os.path.getsize(p), "cards": len(cards),
                      "edges": len(edges), "terms": len(idf),
                      "extra_cards": len(extra_cards), "extra_edges": len(extra_edges)},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
