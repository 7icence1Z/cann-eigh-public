#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""status.py — 从探索树直接看 CANN 进度（替代桌面交接/快照文档）

数据源（全部是探索树与夜车产物，不读桌面散文件）：
  <campaign>/explore/acs/master-<W>.json   最新 L1 裁决（波次/节点/健康/EIG/下一波草案）
  <campaign>/explore/acs/ledger.jsonl      节点树（status=running/uncertain 即未闭合）
  <campaign>/explore/acs/facts.jsonl       事实层
  <campaign>/explore/acs/index.json        卡片索引（可选）
  <vm3>/reports/ingest-<W>.json            最近回灌结果（卡增量 + kb 重建）
  ~/go/cann-kb/kb.json                     记忆库规模

用法：
  python3 ~/go/cann-kb/status.py                 # 人读摘要（默认 lstsq campaign）
  bash  ~/go/cann-kb/status.sh                   # 同上
  python3 ~/go/cann-kb/status.py --json          # 机器读
  python3 ~/go/cann-kb/status.py --campaign /path --vm3-root /path
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

DEFAULT_CAMPAIGN = Path("/home/wzh/go/cannjudge/lstsq")
DEFAULT_VM3 = Path("/home/wzh/go/verimode3")
KB = Path(os.path.expanduser("~/go/cann-kb/kb.json"))


def read_jsonl(p: Path) -> list[dict]:
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    return out


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def newest(pattern: str, root: Path) -> Path | None:
    cands = [p for p in root.glob(pattern) if ".bak" not in p.name]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def newest_master(acs: Path) -> Path | None:
    """按波次编号选最新 master（而非文件 mtime）。
    2026-10-21：追溯补写的 master-W23.json 会让 mtime 排序把 W23 当成「最新波次」，
    掩盖真正的 W28。files 里带 wave 字段的按 wave 数字排序，其余回退 mtime。"""
    import re as _re
    cands = [p for p in acs.glob("master-*.json") if ".bak" not in p.name]
    if not cands:
        return None

    def key(p: Path):
        try:
            w = str(read_json(p).get("wave") or "")
        except Exception:  # noqa: BLE001
            w = ""
        m = _re.match(r"W(\d+)", w)
        return (int(m.group(1)) if m else -1, p.stat().st_mtime)

    return max(cands, key=key)


def orchestrator_summary(vm3: Path, limit: int = 3) -> list[dict]:
    """编排器侧近况（哪些波次已跑完、哪些待裁决）——补 master-*.json 的滞后。"""
    db = vm3 / "state" / "orchestrator.db"
    if not db.exists():
        return []
    try:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
        rows = c.execute(
            "SELECT wave, COUNT(*), "
            "SUM(CASE WHEN verdict='PASS' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN verdict='FAIL' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN verdict IN ('INCONCLUSIVE','NO_RACE') THEN 1 ELSE 0 END), "
            "MAX(finish_at) FROM vp_state GROUP BY wave "
            "ORDER BY MAX(COALESCE(finish_at,'')) DESC LIMIT ?", (limit,)).fetchall()
        c.close()
    except Exception:  # noqa: BLE001
        return []
    return [{"wave": r[0], "total": r[1], "pass": r[2] or 0, "fail": r[3] or 0,
             "inconclusive": r[4] or 0, "last_finish": r[5]} for r in rows]


def collect(camp: Path, vm3: Path) -> dict:
    acs = camp / "explore" / "acs"
    mp = newest_master(acs)
    master = read_json(mp) if mp else {}
    ledger = read_jsonl(acs / "ledger.jsonl")
    facts = read_jsonl(acs / "facts.jsonl")
    index = read_json(acs / "index.json")
    # 2026-10-21：裁决覆盖面 = 全部 master-*.json 的 wave 集合（旧逻辑只看最新一个，
    #   导致 W24/W25 明明已裁决却仍被标「尚未 L1 裁决」）
    decided_waves = sorted({str(read_json(p).get("wave")) for p in acs.glob("master-*.json")
                            if read_json(p).get("wave")})
    ing = newest("ingest-*.json", vm3 / "reports")
    ingest = read_json(ing) if ing else {}
    kb = read_json(KB)

    nodes = master.get("nodes") or []
    dec = Counter(str(n.get("decision") or "?") for n in nodes)
    gain = Counter(str(n.get("info_gain") or "?") for n in nodes)
    health = master.get("health") or {}
    # 2026-10-21：未闭合 = ledger 仍 running/uncertain **且** 卡片无「结果」。
    #   旧逻辑只看 ledger.status，导致已有结论的 g01..g06 长期挂在「未闭合」里。
    idx_nodes = {}
    if isinstance(index, dict):
        for _n in (index.get("nodes") or []):
            if isinstance(_n, dict) and _n.get("node_id"):
                idx_nodes[str(_n["node_id"])] = _n
    open_nodes = [str(x.get("node_id")) for x in ledger
                  if str(x.get("status") or "") in ("running", "uncertain")
                  and not str(x.get("node_id") or "").startswith("root")
                  and not (idx_nodes.get(str(x.get("node_id") or "")) or {}).get("result")]
    doubt = [str(n.get("node_id")) for n in nodes if n.get("decision") == "存疑"]

    return {
        "campaign": str(camp),
        "orchestrator": orchestrator_summary(vm3),
        "master": {"file": str(mp) if mp else None,
                   "wave": master.get("wave"), "ts": master.get("ts"),
                   "by": master.get("by")},
        "nodes": {"ledger": len(ledger), "facts": len(facts),
                  "cards_index": len((index.get("nodes") or index.get("cards") or {})
                                     if isinstance(index, dict) else []),
                  "master_nodes": len(nodes)},
        "verdicts": {"decision": dict(dec), "info_gain": dict(gain)},
        "health": {"inconclusive": len(health.get("inconclusive") or []),
                   "mismatch": len(health.get("mismatch") or []),
                   "not_started": len(health.get("not_started") or []),
                   "input_error": bool(health.get("input_error"))},
        "eig": (master.get("eig") or [])[:3],
        "next_wave": (master.get("next_wave") or [])[:3],
        "kb_brief": {"used": (master.get("kb_brief") or {}).get("used"),
                     "refuted_used": len(((master.get("kb_brief") or {}).get("refuted") or []))},
        "open_nodes": open_nodes[:10],
        "decided_waves": decided_waves,
        "doubt_nodes": doubt[:10],
        "ingest": {"file": str(ing) if ing else None,
                   "wave": ingest.get("wave"),
                   "cards_added": (ingest.get("cards") or {}).get("added"),
                   "rebuild_rc": (ingest.get("rebuild") or {}).get("rc")},
        "kb": {"cards": (kb.get("meta") or {}).get("cards"),
               "edges": (kb.get("meta") or {}).get("edges"),
               "layers": (kb.get("meta") or {}).get("layers")},
    }


def render(d: dict) -> str:
    m, n, v, h = d["master"], d["nodes"], d["verdicts"], d["health"]
    lines = ["# CANN 进度（源：探索树 · 不读桌面交接文档）", ""]
    lines.append("## 最新波次")
    if m["wave"]:
        lines.append("- **%s**（%s，%s）" % (m["wave"], m["by"] or "-", m["ts"] or "-"))
        lines.append("- 节点 %d（ledger %d / facts %d）；裁决：%s；信息量：%s" % (
            n["master_nodes"], n["ledger"], n["facts"],
            json.dumps(v["decision"], ensure_ascii=False),
            json.dumps(v["info_gain"], ensure_ascii=False)))
        lines.append("- 健康：INCONCLUSIVE %d / mismatch %d / 未启动 %d%s" % (
            h["inconclusive"], h["mismatch"], h["not_started"],
            " / ⚠ input_error" if h["input_error"] else ""))
        used = d["kb_brief"]["used"]
        lines.append("- 记忆库对照：kb_brief.used=%s（已排除 %d 条被纳入裁决）" % (
            "未记录（旧格式）" if used is None else used, d["kb_brief"]["refuted_used"]))
    else:
        lines.append("- 未找到 master-*.json（尚未跑过 L1 裁决）")

    lines += ["", "## 编排器近况（含尚未裁决的波次）"]
    orch = d.get("orchestrator") or []
    if orch:
        decided = set(d.get("decided_waves") or [])
        for o in orch:
            tail = "" if o["wave"] in decided else "  ← 已跑完，**尚未 L1 裁决**"
            lines.append("- **%s**：%d 实例，PASS %d / FAIL %d / INCONCLUSIVE %d（%s）%s" % (
                o["wave"], o["total"], o["pass"], o["fail"], o["inconclusive"],
                (o["last_finish"] or "-")[:19], tail))
    else:
        lines.append("- （无 orchestrator.db）")

    lines += ["", "## 未闭合"]
    lines.append("- ledger running/uncertain：%s" % ("、".join(d["open_nodes"]) or "（无）"))
    lines.append("- 主控判「存疑」：%s" % ("、".join(d["doubt_nodes"]) or "（无）"))

    lines += ["", "## 下一步（主控草案）"]
    if d["eig"]:
        for e in d["eig"]:
            lines.append("- EIG %.2f %s（缺口：%s）" % (
                float(e.get("eig") or 0), str(e.get("hypothesis") or "")[:70], str(e.get("gap") or "")[:40]))
    if d["next_wave"]:
        for w in d["next_wave"]:
            lines.append("- %s %s（quota=%s）" % (w.get("vp"), str(w.get("title") or "")[:60], w.get("quota")))
    if not d["eig"] and not d["next_wave"]:
        lines.append("- （无草案）")

    lines += ["", "## 回灌与记忆库"]
    ing, kb = d["ingest"], d["kb"]
    if ing["file"]:
        lines.append("- 最近回灌：%s → 新增卡 %s，kb 重建 rc=%s" % (
            Path(ing["file"]).name, ing["cards_added"], ing["rebuild_rc"]))
    layers = kb.get("layers") or {}
    lines.append("- KB：%s 卡 / %s 边（静态 %s + 回灌 %s）" % (
        kb.get("cards"), kb.get("edges"), layers.get("p1"), layers.get("extra_cards")))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从探索树看 CANN 进度")
    ap.add_argument("--campaign", default=str(DEFAULT_CAMPAIGN))
    ap.add_argument("--vm3-root", default=str(DEFAULT_VM3))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    camp, vm3 = Path(a.campaign), Path(a.vm3_root)
    if not (camp / "explore" / "acs").exists():
        print("探索树不存在：%s" % (camp / "explore" / "acs"), file=sys.stderr)
        return 2
    d = collect(camp, vm3)
    print(json.dumps(d, ensure_ascii=False, indent=1) if a.json else render(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
