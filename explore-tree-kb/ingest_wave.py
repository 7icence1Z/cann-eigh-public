#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ingest_wave.py — 夜间产出回灌进 cann-kb（知识库会随夜车成长）

输入（只读）：
  <campaign>/explore/acs/facts.jsonl      L0 吸收的事实（refs.wave == <wave> 或 auto-<wave>-*）
  <campaign>/explore/acs/master-<wave>.json  L1 主控裁决（nodes / kb_brief / kb_edges）
  <vm3-root>/reports/absorb-<wave>.json   对账（facts_added 列表，历史波次 fallback）

输出（累加层，不碰静态层 P1/P2）：
  ~/go/cann-kb/cards-extra.jsonl  按 node_id 幂等覆盖；schema 与 P1 卡一致
  ~/go/cann-kb/edges-extra.jsonl  只接受 master 显式给出的 kb_edges（人工/LLM 确认过）

随后可选 `build_kb.py --extra` 重建 kb.json（默认开启，--no-rebuild 关闭）。

纪律：
- 不写 ledger.jsonl / facts.jsonl（事实源只读；写入仍由 explore_view.py 串行负责）。
- 没有 master 裁决的 FAIL 不自动判 refuted（避免把"实现错误"误判成"方向否证"）。
- 卡片 node_id 前缀 `wave:`，与 P1 的 `<campaign>:<topic>` 命名空间隔离，随时可整层删除回滚。

用法：
  python3 ingest_wave.py --wave W23
  python3 ingest_wave.py --wave W19 --campaign /home/wzh/go/cannjudge/lstsq --dry-run
  python3 ingest_wave.py --wave W23 --no-rebuild
退出码：0 成功 / 2 参数或输入错误 / 3 重建失败
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_VM3 = Path("/home/wzh/go/verimode3")
DEFAULT_CAMPAIGN = Path("/home/wzh/go/cannjudge/lstsq")
NEG_RE = re.compile(r"Fail|失败|无效|否证|不可|崩溃|超时|零收益|无收益|无加速|排除|不成立|0 分|0分", re.I)
VALID_EDGE_KINDS = {"supports", "refutes", "alternative", "prerequisite", "cross_problem"}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_jsonl(path: Path) -> list[tuple[int, dict]]:
    out: list[tuple[int, dict]] = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append((i, json.loads(line)))
            except Exception:  # noqa: BLE001
                continue
    return out


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def fact_status(fact: dict) -> str:
    """保守映射：只有明确的负结果才进「已排除」，其余进「已知」。"""
    verdict = str(fact.get("verdict") or "").upper()
    claim = str(fact.get("claim") or "")
    if verdict == "INCONCLUSIVE":
        return "unknown"
    if NEG_RE.search(claim):
        return "refuted"
    if verdict in ("PASS", "FAIL") or fact.get("kind") in ("real_machine", "local_sim", "platform_rule"):
        return "observed"
    return "unknown"


def decision_status(decision: str) -> str:
    return {"采信": "observed", "驳回": "refuted", "存疑": "unknown"}.get(decision, "unknown")


def camp_of(node_id, default):
    """按节点前缀判定 campaign（跨题波次：eigh: / lstsq: 混在一个 master 里时用）。"""
    s = str(node_id or "")
    if s.startswith("eigh:"):
        return "eigh"
    if s.startswith("lstsq:"):
        return "lstsq"
    return default


def build_cards(wave: str, camp: Path, vm3: Path, campaign_name: str,
                facts: list[tuple[int, dict]], master: dict, absorb: dict, max_cards: int) -> list[dict]:
    cards: dict[str, dict] = {}

    # ── 1) 事实卡（L0 吸收，一条 VP 一张）──────────────────────────────
    want = set(absorb.get("facts_added") or [])
    picked = []
    for line_no, f in facts:
        fid = str(f.get("fact_id") or "")
        w = str((f.get("refs") or {}).get("wave") or "")
        if w == wave or fid in want or fid.startswith("auto-%s-" % wave):
            picked.append((line_no, f))
    for line_no, f in picked:
        vp = str((f.get("refs") or {}).get("vp") or f.get("fact_id") or "unknown")
        nid = "wave:%s:%s" % (wave, vp)
        claim = str(f.get("claim") or "").strip()
        if not claim:
            continue
        cards[nid] = {
            "campaign": camp_of((f.get("nodes") or [None])[0], campaign_name),
            "node_id": nid,
            "kind": f.get("kind") or "real_machine",
            "claim": claim[:300],
            "evidence": ["verdict=%s" % (f.get("verdict") or "?"),
                         "strength=%s" % (f.get("strength") or "?")],
            "strength": f.get("strength") or "indirect",
            "refs": [{"file": str(camp / "explore/acs/facts.jsonl"), "line": line_no}],
            "status": fact_status(f),
            "superseded_by": None,
            "transfer": None,
            "source_ids": [f.get("fact_id")],
            "wave": wave, "vp": vp,
        }

    # ── 2) 裁决卡（L1 主控，一个探索节点一张）──────────────────────────
    for n in (master.get("nodes") or [])[:max_cards]:
        node = str(n.get("node_id") or "").strip()
        if not node:
            continue
        nid = "wave:%s:%s" % (wave, node)
        reason = str(n.get("reason") or "").strip()
        nxt = str(n.get("next") or "").strip()
        if not reason:
            continue
        claim = "裁决=%s（info_gain=%s）：%s" % (n.get("decision") or "?", n.get("info_gain") or "?", reason)
        if nxt:
            claim += "；下一步：%s" % nxt
        cards[nid] = {
            "campaign": camp_of(node, campaign_name),
            "node_id": nid,
            "kind": "master_verdict",
            "claim": claim[:300],
            "evidence": ["decision=%s" % (n.get("decision") or "?"),
                         "info_gain=%s" % (n.get("info_gain") or "?")]
                        + [str(x) for x in (n.get("evidence_refs") or [])][:3],
            "strength": "indirect",
            "refs": [{"file": str(camp / ("explore/acs/master-%s.json" % wave)), "line": None}],
            "status": decision_status(str(n.get("decision") or "")),
            "superseded_by": None,
            "transfer": None,
            "source_ids": ["master-%s/%s" % (wave, node)],
            "wave": wave, "vp": None,
        }

    return list(cards.values())[:max_cards]


def build_edges(master: dict, new_ids: set[str], kb_ids: set[str]) -> list[dict]:
    out = []
    for e in (master.get("kb_edges") or []):
        try:
            f, t = str(e.get("from") or ""), str(e.get("to") or "")
            kind = str(e.get("kind") or "")
            reason = str(e.get("reason") or "").strip()
        except Exception:  # noqa: BLE001
            continue
        if not f or not t or kind not in VALID_EDGE_KINDS or not reason:
            continue
        if f not in new_ids and f not in kb_ids:
            continue
        if t not in new_ids and t not in kb_ids:
            continue
        out.append({"from": f, "to": t, "kind": kind, "reason": reason[:200],
                    "scope": e.get("scope"), "verdict": e.get("verdict"),
                    "refs": e.get("refs") or [], "_batch": "ingest"})
    return out


def merge_jsonl(path: Path, new_rows: list[dict], key, dry: bool) -> tuple[int, int, int]:
    """按 key 幂等覆盖；key 可为字段名、字段名元组或 callable。返回 (原有, 新增, 更新)。"""
    if callable(key):
        keyfn = key
    elif isinstance(key, (tuple, list)):
        keyfn = lambda r: "|".join(str(r.get(k, "")) for k in key)  # noqa: E731
    else:
        keyfn = lambda r: str(r.get(key, ""))  # noqa: E731

    old = {keyfn(r): r for _, r in read_jsonl(path)}
    before = len(old)
    added = updated = 0
    for r in new_rows:
        k = keyfn(r)
        if k in old:
            if old[k] != r:
                updated += 1
        else:
            added += 1
        old[k] = r
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            for k in sorted(old):
                fh.write(json.dumps(old[k], ensure_ascii=False, separators=(",", ":")) + "\n")
        tmp.replace(path)
    return before, added, updated


def load_kb_ids() -> set[str]:
    p = HERE / "kb.json"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return {str(c.get("node_id")) for c in (d.get("cards") or []) if c.get("node_id")}
    except Exception:  # noqa: BLE001
        return set()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="夜间产出回灌 cann-kb")
    ap.add_argument("--wave", required=True)
    ap.add_argument("--campaign", default=str(DEFAULT_CAMPAIGN))
    ap.add_argument("--campaign-name", default="")
    ap.add_argument("--vm3-root", default=str(DEFAULT_VM3))
    ap.add_argument("--kb-dir", default=str(HERE))
    ap.add_argument("--max-cards", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-rebuild", action="store_true", help="只写 extra 层，不重建 kb.json")
    a = ap.parse_args(argv)

    camp = Path(a.campaign)
    vm3 = Path(a.vm3_root)
    kbdir = Path(a.kb_dir)
    campaign_name = a.campaign_name or camp.name or "lstsq"

    facts_path = camp / "explore/acs/facts.jsonl"
    master_path = camp / ("explore/acs/master-%s.json" % a.wave)
    absorb_path = vm3 / "reports" / ("absorb-%s.json" % a.wave)

    facts = read_jsonl(facts_path)
    master = read_json(master_path)
    absorb = read_json(absorb_path)

    if not facts and not master:
        print("[ingest] 无输入：%s / %s" % (facts_path, master_path), file=sys.stderr)
        return 2

    cards = build_cards(a.wave, camp, vm3, campaign_name, facts, master, absorb, a.max_cards)
    new_ids = {c["node_id"] for c in cards}
    kb_ids = load_kb_ids()
    edges = build_edges(master, new_ids, kb_ids)

    cp = kbdir / "cards-extra.jsonl"
    ep = kbdir / "edges-extra.jsonl"
    old_n, add_n, upd_n = merge_jsonl(cp, cards, "node_id", a.dry_run)
    old_e, add_e, upd_e = merge_jsonl(ep, edges, ("from", "to", "kind"), a.dry_run)

    summary = {
        "wave": a.wave, "ts": now_iso(), "dry_run": a.dry_run,
        "campaign": str(camp), "campaign_name": campaign_name,
        "inputs": {"facts_lines": len(facts), "master_nodes": len(master.get("nodes") or []),
                   "master_kb_edges": len(master.get("kb_edges") or []),
                   "absorb_present": bool(absorb)},
        "cards": {"total_after": old_n + add_n + upd_n, "added": add_n, "updated": upd_n,
                  "status": {s: sum(1 for c in cards if c["status"] == s)
                             for s in ("observed", "refuted", "unknown")},
                  "path": str(cp)},
        "edges": {"total_after": old_e + add_e + upd_e, "added": add_e, "updated": upd_e,
                  "path": str(ep)},
        "rebuild": None,
    }

    if not a.no_rebuild and not a.dry_run:
        r = subprocess.run([sys.executable, str(kbdir / "build_kb.py"), "--extra"],
                           capture_output=True, text=True, timeout=180)
        summary["rebuild"] = {"rc": r.returncode,
                              "stdout": (r.stdout or "").strip()[:400],
                              "stderr": (r.stderr or "").strip()[:400]}

    out = vm3 / "reports" / ("ingest-%s.json" % a.wave)
    if not a.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if summary["rebuild"] and summary["rebuild"]["rc"] != 0:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
