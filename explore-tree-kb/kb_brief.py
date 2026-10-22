#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kb_brief.py — CANN 探索树知识库（cann-kb）的「入口协议」适配层。

把 `kb.json`（P1 结论卡 + P2 边 + 夜间回灌 extra 层）转成蓝图 §6 规定的三行契约：

    已知：<≤3 条，带 node_id 与 refs>
    已排除：<≤3 条，带 node_id 与 refs，24h 内不得重试>
    未测：<≤3 条，按可探索性排序>

供三层消费者使用：
  1. L1 主控（master_wave.sh 渲染任务书前预注入）
  2. 10 个执行实例（graph.py render_brief 预注入）
  3. 人工 / 任意 agent（bash ~/go/cann-kb/entry.sh "<问题>"）

设计约束：
- 零依赖（纯 stdlib），复用 cann_search.py 的分词/向量口径，保证与 entry.sh 结果一致。
- 只读 kb.json；**不写**任何探索树/记忆数据（回灌由 ingest_wave.py 负责）。
- 失败必须可降级：找不到 kb.json 时输出 KB_UNAVAILABLE 并给非零码，但绝不抛栈打断夜车。

用法：
  python3 kb_brief.py "n=200 为什么超时"                  # 人读三行契约
  python3 kb_brief.py "..." --json                        # 机器读（graph.py 用）
  python3 kb_brief.py "..." --out /tmp/b.md --budget 900
  python3 kb_brief.py --brief                             # 库概览（同 cann_search --brief）
退出码：0 正常 / 2 参数错误 / 3 知识库不可用 / 4 --strict 且无命中
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    from cann_search import encode, cos, tokenize  # 同目录，口径一致
except Exception:  # noqa: BLE001 — 极端情况下退化为自带实现
    import math

    def tokenize(text):
        text = str(text).lower()
        toks = [m.group(0) for m in re.finditer(r"[a-z_][a-z0-9_.:/+-]{1,}|[0-9]+(?:\.[0-9]+)?", text)]
        cjk = "".join(re.findall(r"[\u4e00-\u9fff]", text))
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

KB_PATH = os.environ.get("CANN_KB_PATH", os.path.join(HERE, "kb.json"))
MAX_CLAIM = 96          # 单条 claim 截断（人读）
CONFLICT_MIN_SCORE = 0.30  # 与「已排除」卡相似度超过此值 ⇒ 标冲突
NEG_RE = re.compile(r"待验证|未测|未知|unknown|待确认", re.I)


# ── 检索 ────────────────────────────────────────────────────────────────
def load_kb(path: str = "") -> dict:
    p = path or KB_PATH
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rank(kb: dict, query: str, campaign: str = "", k: int = 12) -> list[tuple[float, dict]]:
    qv = encode(query, kb.get("idf") or {})
    out: list[tuple[float, dict]] = []
    for i, c in enumerate(kb.get("cards") or []):
        if campaign and c.get("campaign") != campaign:
            continue
        vec = (kb.get("vectors") or [])[i] if i < len(kb.get("vectors") or []) else {}
        s = cos(qv, vec)
        if s > 0.01:
            out.append((s, c))
    out.sort(key=lambda x: -x[0])
    return out[:k]


def classify(scored: list[tuple[float, dict]]) -> dict:
    """把命中分成 已知 / 已排除 / 未测（superseded 直接丢弃，符合 §7 风险缓解）。"""
    known, refuted, untested, superseded = [], [], [], 0
    for s, c in scored:
        st = c.get("status")
        if st == "superseded" or c.get("superseded_by"):
            superseded += 1
            continue
        if st == "refuted":
            refuted.append((s, c))
        elif st == "observed" and c.get("strength") in ("direct", "indirect") and not NEG_RE.search(c.get("claim", "")):
            known.append((s, c))
        else:
            untested.append((s, c))
    # 补位：已知不足时把 weak observed 也计入（标记 weak），未测不足时用剩余 observed 补
    if len(known) < 3:
        for s, c in untested[:]:
            if c.get("status") == "observed":
                untested.remove((s, c))
                known.append((s, c))
            if len(known) >= 3:
                break
    return {"known": known, "refuted": refuted, "untested": untested, "superseded": superseded}


def rank_by_status(kb: dict, query: str, campaign: str, status: str, k: int = 3,
                   floor: float = 0.005) -> list[tuple[float, dict]]:
    """按 status 单独检索（「已排除」独立取 top-k，避免被 observed 挤出候选窗口）。"""
    qv = encode(query, kb.get("idf") or {})
    out = []
    for i, c in enumerate(kb.get("cards") or []):
        if campaign and c.get("campaign") != campaign:
            continue
        if c.get("status") != status or c.get("superseded_by"):
            continue
        vec = (kb.get("vectors") or [])[i] if i < len(kb.get("vectors") or []) else {}
        s = cos(qv, vec)
        if s > floor:
            out.append((s, c))
    out.sort(key=lambda x: -x[0])
    return out[:k]


def neighbours(kb: dict, hits: list[dict], limit: int = 4) -> list[dict]:
    ids = {c.get("node_id") for c in hits}
    seen, out = set(), []
    for nid in ids:
        for e in (kb.get("adj") or {}).get(nid, [])[:3]:
            key = (nid, e.get("to"), e.get("kind"))
            if e.get("to") in ids or key in seen:
                continue
            seen.add(key)
            out.append({"from": nid, "to": e.get("to"), "kind": e.get("kind"),
                        "reason": (e.get("reason") or "")[:80]})
            if len(out) >= limit:
                return out
    return out


def conflicts(known_or_untested: list[tuple[float, dict]], refuted: list[tuple[float, dict]]) -> list[dict]:
    """查询意图与「已排除」卡高度相似 ⇒ 该方向已被否证，提醒调用方别重走。"""
    if not refuted:
        return []
    out = []
    for s, c in known_or_untested[:5]:
        for rs, rc in refuted:
            if s >= CONFLICT_MIN_SCORE and rs >= CONFLICT_MIN_SCORE:
                out.append({"hit": c.get("node_id"), "refuted": rc.get("node_id"),
                            "kind": "similar-direction-refuted",
                            "reason": (rc.get("claim") or "")[:120]})
    return out[:3]


# ── 格式化 ──────────────────────────────────────────────────────────────
def _refs(c: dict) -> str:
    refs = c.get("refs") or []
    parts = []
    for r in refs[:1]:
        if isinstance(r, dict):
            f, ln = r.get("file", ""), r.get("line")
            parts.append("%s%s" % (f, (":%s" % ln) if ln else ""))
    if c.get("refs_line"):
        parts.append(c["refs_line"])
    return ", ".join(parts)


def _one(c: dict) -> str:
    claim = (c.get("claim") or "").strip().replace("\n", " ")
    if len(claim) > MAX_CLAIM:
        claim = claim[:MAX_CLAIM] + "…"
    tag = c.get("campaign", "?")
    extra = ""
    if c.get("transfer"):
        t = c["transfer"] or {}
        if t.get("verdict"):
            extra = " [transfer %s→%s: %s]" % (t.get("from", "?"), t.get("to", "?"), t.get("verdict"))
    ref = _refs(c)
    return "`%s` (%s) %s%s%s" % (c.get("node_id"), tag, claim, extra, (" 〔%s〕" % ref) if ref else "")


def render(rows: dict, kb: dict, query: str, budget: int = 700) -> str:
    """三行契约必须都在（闸门要读），因此按配额逐行裁剪，而不是超预算就 break。"""
    lines = ["### 记忆库对照（cann-kb · 自动生成，勿手改）"]
    groups = [
        ("已知", rows["known"]),
        ("已排除（24h 内不要再试）", rows["refuted"]),
        ("未测", rows["untested"]),
    ]
    head = len(lines[0])
    # 预留：库规模行 + 冲突行 ~120 字符；三行平分剩余
    per = max(120, (budget - head - 140) // 3)
    for title, items in groups:
        pick = items[:3]
        prefix = "- **%s**：" % title
        if pick:
            body = "；".join(_one(c) for _, c in pick)
            line = prefix + body
            if len(line) > per:
                line = line[: max(len(prefix), per - 1)] + "…"
            lines.append(line)
        else:
            lines.append(prefix + "（无命中）")
    used = sum(len(x) for x in lines)
    stats = kb.get("meta") or {}
    nb = neighbours(kb, [c for _, c in (rows["known"] + rows["untested"])[:4]])
    if nb and used < budget:
        line = "- **相邻边**：" + "；".join("%s -[%s]-> %s" % (n["from"], n["kind"], n["to"]) for n in nb)
        if used + len(line) <= budget:
            lines.append(line[: max(0, budget - used - 1)])
    if rows.get("conflicts"):
        lines.append("- **⚠ 冲突（该方向已被否证）**：" + "；".join(
            "%s ≈ %s：%s" % (c["hit"], c["refuted"], c["reason"]) for c in rows["conflicts"]))
    lines.append("- 库规模：%s 卡 / %s 边 · 查询：「%s」" % (
        stats.get("cards", len(kb.get("cards") or [])),
        stats.get("edges", len(kb.get("edges") or [])),
        query[:80]))
    return "\n".join(lines)


def as_json(rows: dict, kb: dict, query: str, campaign: str) -> dict:
    def dump(items):
        return [{"node_id": c.get("node_id"), "claim": c.get("claim"),
                 "campaign": c.get("campaign"), "kind": c.get("kind"),
                 "status": c.get("status"), "strength": c.get("strength"),
                 "refs": c.get("refs") or [], "score": round(s, 4),
                 "transfer": c.get("transfer")}
                for s, c in items[:3]]
    return {
        "query": query,
        "campaign": campaign or "all",
        "known": dump(rows["known"]),
        "refuted": dump(rows["refuted"]),
        "untested": dump(rows["untested"]),
        "conflicts": rows.get("conflicts") or [],
        "neighbours": neighbours(kb, [c for _, c in (rows["known"] + rows["untested"])[:4]]),
        "kb": {"cards": (kb.get("meta") or {}).get("cards"),
               "edges": (kb.get("meta") or {}).get("edges"),
               "path": KB_PATH},
        "hit_counts": {"known": len(rows["known"]), "refuted": len(rows["refuted"]),
                       "untested": len(rows["untested"]), "superseded": rows["superseded"]},
    }


def overview(kb: dict) -> str:
    cards = kb.get("cards") or []
    st = Counter(c.get("status") for c in cards)
    by = Counter(c.get("campaign") for c in cards)
    out = ["# CANN 知识库概览", "",
           "- 卡片 %d / 边 %d" % (len(cards), len(kb.get("edges") or [])),
           "- status: " + json.dumps(dict(st), ensure_ascii=False),
           "- campaign: " + json.dumps(dict(by), ensure_ascii=False), ""]
    for title, sts in (("已知", ("observed",)), ("已排除", ("refuted",))):
        out.append("## %s" % title)
        for c in [x for x in cards if x.get("status") in sts][:5]:
            out.append("- " + _one(c))
        out.append("")
    return "\n".join(out)


# ── CLI ────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="cann-kb 入口协议：已知/已排除/未测 三行契约")
    ap.add_argument("query", nargs="*", help="具体问题（越具体越好，含 n=/case/文件名）")
    ap.add_argument("--campaign", default="", help="eigh|lstsq|platform|shared|misc；默认全库（跨题边才是价值）")
    ap.add_argument("-k", type=int, default=12)
    ap.add_argument("--budget", type=int, default=700, help="人读输出字符预算")
    ap.add_argument("--json", action="store_true", help="输出 JSON（graph.py / 主控用）")
    ap.add_argument("--out", default="", help="写入文件（stdout 仍输出；JSON 模式写 JSON）")
    ap.add_argument("--brief", action="store_true", help="库概览")
    ap.add_argument("--strict", action="store_true", help="无命中时返回码 4（闸门用）")
    ap.add_argument("--kb", default="", help="kb.json 路径（默认 ~/go/cann-kb/kb.json）")
    ap.add_argument("--label", default="", help="查询前缀标签（如 'W23 VP-501'）")
    a = ap.parse_args(argv)

    try:
        kb = load_kb(a.kb)
    except Exception as exc:  # noqa: BLE001
        msg = "KB_UNAVAILABLE: %s (%s)" % (KB_PATH, exc)
        print(msg, file=sys.stderr)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(msg + "\n")
        return 3

    if a.brief or not a.query:
        txt = overview(kb)
        print(txt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        return 0

    q = " ".join(a.query)
    if a.label:
        q = "%s %s" % (a.label, q)
    scored = rank(kb, q, a.campaign, a.k)
    rows = classify(scored)
    # 「已排除」独立检索：它是防重走死路的闸门，不能被 observed 卡挤出候选窗口
    if len(rows["refuted"]) < 3:
        have = {c.get("node_id") for _, c in rows["refuted"]}
        for s2, c2 in rank_by_status(kb, q, a.campaign, "refuted", 3):
            if c2.get("node_id") not in have:
                rows["refuted"].append((s2, c2))
    rows["conflicts"] = conflicts(rows["known"] + rows["untested"], rows["refuted"])

    hits = sum(len(rows[k]) for k in ("known", "refuted", "untested"))
    if a.json:
        payload = as_json(rows, kb, q, a.campaign)
        payload["kb_unavailable"] = False
        txt = json.dumps(payload, ensure_ascii=False, indent=1)
    else:
        txt = render(rows, kb, q, max(300, a.budget))
        if hits == 0:
            txt += "\n- **结论：库内无对应条目** ⇒ 视为新方向；实验后必须回灌。"

    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    if a.strict and hits == 0:
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
