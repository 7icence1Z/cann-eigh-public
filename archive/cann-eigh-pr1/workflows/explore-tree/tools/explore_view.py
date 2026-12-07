#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""explore_view.py — 探索图谱的索引层/事实层/视图层（P0）

设计蓝图：explore/DESIGN-explore-graph-20261019.md

三层：
  L1 acs/ledger.jsonl   节点树（只读，永不改写）
  L2 acs/index.json     从卡片 yaml 事实段派生的索引（可重建）
  L3 acs/facts.jsonl    不可变观测，独立 prev_hash 链（单调追加）

四视图：matrix（假设×case 证据矩阵）/ gaps（EIG 缺口）/ brief（一页摘要）

用法（--root 可省，默认脚本上两级）：
  python3 explore_view.py index
  python3 explore_view.py fact-add --json '{"kind":"real_machine", ...}'
  python3 explore_view.py facts-verify
  python3 explore_view.py matrix
  python3 explore_view.py gaps [--top 5]
  python3 explore_view.py brief

退出码：0 正常 / 1 校验失败 / 2 输入错误
"""
import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone

STATUSES = ("running", "done", "dead_end", "uncertain")
GENESIS = "GENESIS"
CASES = ["c%d" % i for i in range(12)]


# ---------- 基础设施 ----------

def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def line_hash(raw):
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def die(msg, code=2):
    sys.stderr.write("explore_view: %s\n" % msg)
    return code


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                out.append((i, json.loads(line), line))
            except Exception as exc:
                out.append((i, None, line))
                sys.stderr.write("warn: %s:%d JSON 非法: %s\n" % (path, i, exc))
    return out


def resolve_root(explicit):
    if explicit:
        return os.path.abspath(explicit)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))


def paths(root):
    return {
        "ledger": os.path.join(root, "explore", "acs", "ledger.jsonl"),
        "facts": os.path.join(root, "explore", "acs", "facts.jsonl"),
        "index": os.path.join(root, "explore", "acs", "index.json"),
        "cards": os.path.join(root, "explore", "lstsq"),
    }


# ---------- 卡片解析（三级降级） ----------

KEYMAP = {
    "node_id": "node_id", "parent": "parent", "domain": "domain",
    "假设": "hypothesis", "已试动作": "actions", "结果": "result",
    "证据指针": "evidence", "候选子女方向": "candidates",
    "exit_ref": "exit_ref", "side_effects": "side_effects",
}
LIST_KEYS = {"actions", "evidence", "candidates", "side_effects"}


def _loose_parse(raw):
    """手工逐行解析 yaml 段：key: value + 缩进列表。"""
    out, cur = {}, None
    for line in raw.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stripped = line.strip()
        if stripped.startswith("- "):
            if cur:
                out.setdefault(cur, []).append(stripped[2:].strip())
            continue
        m = re.match(r"^([^:：]+)[:：]\s*(.*)$", stripped)
        if not m:
            continue
        k, v = m.group(1).strip(), m.group(2).strip()
        key = KEYMAP.get(k, k)
        cur = key
        if v:
            out[key] = v
        else:
            out.setdefault(key, [])
    return out


def parse_card(path):
    """返回 (dict, parse_level)。parse_level ∈ strict|loose|raw。"""
    try:
        text = open(path, encoding="utf-8").read()
    except Exception:
        return {"card_path": path}, "raw"
    m = re.search(r"```ya?ml\s*\n(.*?)```", text, re.S)
    if not m:
        return {"card_path": path}, "raw"
    raw = m.group(1)
    data, level = None, "raw"
    try:
        import yaml  # 可选依赖
        loaded = yaml.safe_load(raw)
        if isinstance(loaded, dict) and loaded:
            data, level = loaded, "strict"
    except Exception:
        data = None
    if data is None:
        loose = _loose_parse(raw)
        if loose:
            data, level = loose, "loose"
    if data is None:
        return {"card_path": path}, "raw"
    norm = {}
    for k, v in data.items():
        key = KEYMAP.get(str(k).strip(), str(k).strip())
        norm[key] = v
    norm["card_path"] = path
    if isinstance(norm.get("actions"), str):
        norm["actions"] = [norm["actions"]]
    for k in LIST_KEYS:
        if isinstance(norm.get(k), str):
            norm[k] = [norm[k]]
    norm.setdefault("side_effects", [])
    return norm, level


# ---------- 子命令：index ----------

def cmd_index(root):
    p = paths(root)
    entries = [(n, e) for n, e, _ in read_jsonl(p["ledger"]) if e]
    if not entries:
        return die("ledger 为空或不可读: %s" % p["ledger"], 1)

    nodes = []
    seen = set()
    for _, e in entries:
        nid = e.get("node_id")
        if not nid or nid in seen:
            continue
        seen.add(nid)
        rec = {
            "node_id": nid,
            "parent": e.get("parent"),
            "status": e.get("status"),
            "ts": e.get("ts"),
            "exit_ref_ledger": e.get("exit_ref"),
            "parse": "raw",
        }
        card = e.get("card_path")
        if not (card and os.path.exists(card)):
            # 回退：按约定 <cards>/<node_id>.md 找卡（ledger 只读，不能改指向）
            fallback = os.path.join(p["cards"], "%s.md" % nid)
            if os.path.exists(fallback):
                card = fallback
        if card and os.path.exists(card):
            parsed, level = parse_card(card)
            # 卡片的 yaml node_id 不得反覆盖 ledger 的 node_id（2026-10-19 master 发现：
            # n-lastslot-trigger 的 card_path 误指向 n-k3-c-last.md，导致索引里节点消失+重复）。
            if parsed.get("node_id") and parsed["node_id"] != nid:
                fallback = os.path.join(p["cards"], "%s.md" % nid)
                if os.path.exists(fallback):
                    card = fallback
                    parsed, level = parse_card(card)
            rec.update({k: v for k, v in parsed.items()
                        if k not in ("card_path", "node_id")})
            rec["card_path"] = card
            rec["parse"] = level
        else:
            rec["card_path"] = card
        nodes.append(rec)

    out = {
        "generated_at": now_iso(),
        "ledger": p["ledger"],
        "n_nodes": len(nodes),
        "parse_stats": {
            lv: sum(1 for r in nodes if r["parse"] == lv)
            for lv in ("strict", "loose", "raw")
        },
        "nodes": nodes,
    }
    with open(p["index"], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    st = out["parse_stats"]
    print("index: %d nodes → %s" % (len(nodes), p["index"]))
    print("parse: strict=%d loose=%d raw=%d" % (st["strict"], st["loose"], st["raw"]))
    return 0


# ---------- 子命令：fact-add / facts-verify ----------

FACT_REQUIRED = ("kind", "claim", "nodes")


def cmd_fact_add(root, payload):
    p = paths(root)
    try:
        obj = json.loads(payload)
    except Exception as exc:
        return die("--json 非法: %s" % exc)
    for k in FACT_REQUIRED:
        if not obj.get(k):
            return die("缺少字段: %s" % k)
    if obj["kind"] not in ("real_machine", "local_sim", "platform_rule", "literature"):
        return die("kind 非法: %s" % obj["kind"])

    rows = read_jsonl(p["facts"])
    prev = GENESIS
    if rows:
        last = rows[-1][2]
        if rows[-1][1] is None:
            return die("facts.jsonl 末行非法，拒绝追加", 1)
        prev = line_hash(last)
    obj.setdefault("ts", now_iso())
    obj.setdefault("fact_id", "f-%03d" % (len(rows) + 1))
    obj.setdefault("strength", "direct")
    obj["prev_hash"] = prev
    line = dumps(obj)
    with open(p["facts"], "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    print("fact-add: %s (%s) prev=%s" % (obj["fact_id"], obj["kind"], prev))
    return 0


def cmd_facts_verify(root):
    p = paths(root)
    rows = read_jsonl(p["facts"])
    if not rows:
        print("facts: 0 行（空，视为 ok）")
        return 0
    prev = GENESIS
    bad = 0
    for lineno, obj, raw in rows:
        if obj is None:
            print("FAIL line %d: JSON 非法" % lineno)
            bad += 1
            continue
        if obj.get("prev_hash") != prev:
            print("FAIL line %d: prev_hash 失配 (%s != %s)" % (lineno, obj.get("prev_hash"), prev))
            bad += 1
        prev = line_hash(raw)
    print("facts-verify: %s（%d 行）" % ("ok" if bad == 0 else "FAIL %d" % bad, len(rows)))
    return 0 if bad == 0 else 1


# ---------- 视图：matrix ----------

def baseline_cases(facts):
    for f in facts:
        if f.get("baseline"):
            return f.get("cases") or {}
    return {}


def cmd_matrix(root):
    p = paths(root)
    entries = [(n, e) for n, e, _ in read_jsonl(p["ledger"]) if e]
    facts = [f for _, f, _ in read_jsonl(p["facts"]) if f]
    base = baseline_cases(facts)

    per_node = {}
    for f in facts:
        for nid in f.get("nodes") or []:
            per_node.setdefault(nid, []).append(f)

    order, status = [], {}
    for _, e in entries:
        nid = e.get("node_id")
        if nid and nid not in status:
            order.append(nid)
            status[nid] = e.get("status")

    hdr = "%-24s %-9s " % ("node", "status") + " ".join("%4s" % c for c in CASES)
    print(hdr)
    print("-" * len(hdr))
    filled = 0
    for nid in order:
        fl = per_node.get(nid) or []
        row = {}
        for c in CASES:
            mark = "—"
            for f in fl:
                cases = f.get("cases") or {}
                if c not in cases or cases[c] is None:
                    continue
                if f.get("baseline"):
                    mark = "=实"
                    continue
                b = base.get(c)
                if b is None:
                    mark = "•实"
                    continue
                d = float(cases[c]) - float(b)
                sym = "+" if d > 1e-3 else ("−" if d < -1e-3 else "~")
                mark = sym + ("实" if f["kind"] == "real_machine" else "本")
            row[c] = mark
            if mark != "—":
                filled += 1
        print("%-24s %-9s " % (nid[:24], (status.get(nid) or "?")[:9]) + " ".join("%4s" % row[c] for c in CASES))
    denom = len(order) * 12
    print("\n证据覆盖率: %d/%d = %.1f%%（= 基线 / + 支持 / ✗ 反证 / − 削弱 / ~ 部分 / — 未测）"
          % (filled, denom, 100.0 * filled / max(denom, 1)))
    return 0


# ---------- 视图：gaps ----------

def cmd_gaps(root, top):
    p = paths(root)
    entries = [(n, e) for n, e, _ in read_jsonl(p["ledger"]) if e]
    facts = [f for _, f, _ in read_jsonl(p["facts"]) if f]

    # 节点 → 直接证据事实
    direct = {}
    affected = {}
    for f in facts:
        for nid in f.get("nodes") or []:
            if f.get("kind") in ("real_machine", "platform_rule"):
                direct.setdefault(nid, []).append(f.get("fact_id"))
            for c in (f.get("cases") or {}):
                affected.setdefault(nid, set()).add(c)

    cands = []
    latest = {}
    for _, e in entries:
        latest[e.get("node_id")] = e
    for nid, e in latest.items():
        st = e.get("status")
        if st not in ("running", "uncertain") or nid == "root":
            continue
        cases = affected.get(nid) or set()
        n_aff = max(len(cases), 1)
        ev = direct.get(nid) or []
        gap = 1.0 if not ev else 0.3
        eig = n_aff * gap
        cands.append((eig, nid, st, ",".join(sorted(cases)) or "all", ",".join(ev) or "无", e.get("exit_ref") or ""))

    # 卡片里的候选子女方向（未开节点）
    if os.path.exists(p["index"]):
        idx = json.load(open(p["index"], encoding="utf-8"))
        for n in idx.get("nodes", []):
            for c in (n.get("candidates") or []):
                cands.append((len(affected.get(n["node_id"]) or {"x"}) * 0.25, "cand:" + n["node_id"],
                              "candidate", "all", "无", str(c)[:60]))

    cands.sort(reverse=True)
    print("gaps（EIG 降序，top %d）" % top)
    print("%-6s %-30s %-10s %-22s %-12s %s" % ("EIG", "节点/候选", "状态", "影响 case", "直接证据", "备注"))
    for eig, nid, st, cases, ev, note in cands[:top]:
        print("%-6.1f %-30s %-10s %-22s %-12s %s" % (eig, nid[:30], st, cases[:22], ev[:12], note[:40]))
    return 0


# ---------- 视图：brief ----------

def cmd_brief(root):
    p = paths(root)
    entries = [(n, e) for n, e, _ in read_jsonl(p["ledger"]) if e]
    facts = [f for _, f, _ in read_jsonl(p["facts"]) if f]
    latest = {}
    for _, e in entries:
        latest[e.get("node_id")] = e

    print("# 探索图谱 brief（%s）\n" % now_iso())
    print("## 1. 已确证（real_machine / platform_rule）")
    for f in facts:
        if f.get("kind") in ("real_machine", "platform_rule") and f.get("strength") == "direct":
            print("- [%s] %s" % (f.get("fact_id"), f.get("claim")))
    print("\n## 2. 已排除（dead_end 节点）")
    for nid, e in latest.items():
        if e.get("status") == "dead_end":
            print("- %s  ← %s" % (nid, e.get("exit_ref") or "—"))
    print("\n## 3. 未测缺口（running）")
    for nid, e in latest.items():
        if e.get("status") in ("running", "uncertain"):
            print("- %s  ← %s" % (nid, e.get("exit_ref") or "待定义"))
    print("\n## 4. 统计")
    print("- 节点 %d（done %d / dead_end %d / running %d）"
          % (len(latest),
             sum(1 for e in latest.values() if e.get("status") == "done"),
             sum(1 for e in latest.values() if e.get("status") == "dead_end"),
             sum(1 for e in latest.values() if e.get("status") == "running")))
    print("- 事实 %d（real_machine %d / local_sim %d / platform_rule %d）"
          % (len(facts),
             sum(1 for f in facts if f.get("kind") == "real_machine"),
             sum(1 for f in facts if f.get("kind") == "local_sim"),
             sum(1 for f in facts if f.get("kind") == "platform_rule")))
    return 0


# ---------- main ----------

def main(argv):
    ap = argparse.ArgumentParser(description="探索图谱索引/事实/视图（P0）")
    ap.add_argument("--root", default=None, help="campaign 根（默认脚本上两级）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    fa = sub.add_parser("fact-add")
    fa.add_argument("--json", required=True)
    sub.add_parser("facts-verify")
    sub.add_parser("matrix")
    g = sub.add_parser("gaps")
    g.add_argument("--top", type=int, default=6)
    sub.add_parser("brief")
    args = ap.parse_args(argv)

    root = resolve_root(args.root)
    if args.cmd == "index":
        return cmd_index(root)
    if args.cmd == "fact-add":
        return cmd_fact_add(root, args.json)
    if args.cmd == "facts-verify":
        return cmd_facts_verify(root)
    if args.cmd == "matrix":
        return cmd_matrix(root)
    if args.cmd == "gaps":
        return cmd_gaps(root, args.top)
    if args.cmd == "brief":
        return cmd_brief(root)
    return die("未知子命令")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
