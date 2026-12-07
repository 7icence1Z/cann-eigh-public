#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""absorb_wave.py — L0 夜间吸收器（确定性，无 LLM）

把 verimode3 一个波次的实例产物（result.json 的 exploration 段）吸收进探索树：
  result.json ──→ explore/acs/ledger.jsonl（append，已存在则跳过）
             ──→ explore/acs/facts.jsonl （独立哈希链，按 refs.vp 去重）
             ──→ reports/absorb-<wave>.json（对账 + 健康检查）

设计蓝图：cannjudge/lstsq/explore/DESIGN-explore-graph-20261019.md（§4 P0 + L0）
纪律：只 append，不改任何历史行；不提交平台；不改 result.json。

用法：
  python3 tools/absorb_wave.py --wave W19 [--campaign PATH] [--dry-run] [--no-facts]
退出码：0 正常 / 1 有 BLOCKED（parent 缺失等） / 2 输入错误
"""
import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CAMPAIGN = Path("/home/wzh/go/cannjudge/lstsq")
EXPLORE_LEDGER = Path("/mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/scripts/explore_ledger.py")
VALID_VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE")


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def dumps(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def load_jsonl(path):
    out = []
    if not path.exists():
        return out
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append((i, json.loads(line), line))
            except Exception:
                out.append((i, None, line))
    return out


def registry_points(wave):
    """从 registry yaml 取该波次的 points（id + parent 提示）。"""
    import yaml
    reg = ROOT / "registry" / "verification-points.yaml"
    d = yaml.safe_load(reg.read_text(encoding="utf-8"))
    return [p for p in d.get("points", []) if p.get("wave") == wave]


def vp_state():
    db = ROOT / "state" / "orchestrator.db"
    if not db.exists():
        return {}
    c = sqlite3.connect(str(db))
    try:
        return {r[0]: {"status": r[1], "verdict": r[2]}
                for r in c.execute("SELECT vp,status,verdict FROM vp_state")}
    finally:
        c.close()


def append_ledger(ledger, node, parent, status, card, exit_ref, dry):
    """调用官方工具 append（它自带哈希链与重复/父节点校验）。"""
    if dry:
        return "DRY", ""
    cmd = [sys.executable, str(EXPLORE_LEDGER), "--file", str(ledger), "append",
           "--node", node, "--parent", parent, "--status", status,
           "--exit-ref", exit_ref]
    if card and os.path.exists(card):
        cmd += ["--card", str(card)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return ("OK" if r.returncode == 0 else "BLOCKED"), (r.stdout + r.stderr).strip()


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True)
    ap.add_argument("--campaign", default=str(DEFAULT_CAMPAIGN))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-facts", action="store_true")
    a = ap.parse_args(argv)

    camp = Path(a.campaign)
    ledger = camp / "explore" / "acs" / "ledger.jsonl"
    facts = camp / "explore" / "acs" / "facts.jsonl"
    cards = camp / "explore" / "lstsq"
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    pts = registry_points(a.wave)
    if not pts:
        print("absorb: registry 里没有 wave=%s 的点" % a.wave)
        return 2

    ledger_rows = load_jsonl(ledger)
    existing_nodes = {e.get("node_id") for _, e, _ in ledger_rows if e}
    fact_rows = load_jsonl(facts)
    seen_vp = set()
    for _, f, _ in fact_rows:
        if f:
            vp = (f.get("refs") or {}).get("vp")
            if vp:
                seen_vp.add(vp)
    prev_hash = hashlib.sha256(fact_rows[-1][2].encode()).hexdigest()[:16] if fact_rows else "GENESIS"

    vps = vp_state()
    rep = {"wave": a.wave, "ts": now_iso(), "dry_run": a.dry_run,
           "absorbed": [], "skipped_existing": [], "missing": [],
           "inconclusive": [], "mismatch": [], "blocked": [],
           "not_started": [], "facts_added": []}

    for p in pts:
        vp = p["id"]
        idir = ROOT / "instances" / vp
        rf = idir / "result.json"
        st = vps.get(vp) or {}
        if st.get("status") == "READY" and not rf.exists():
            rep["not_started"].append(vp)
            continue
        if not rf.exists():
            rep["missing"].append(vp)
            continue
        try:
            r = json.loads(rf.read_text(encoding="utf-8"))
        except Exception as exc:
            rep["missing"].append("%s(bad_json:%s)" % (vp, exc))
            continue

        verdict = str(r.get("verdict") or "")
        if verdict not in VALID_VERDICTS:
            rep["blocked"].append({"vp": vp, "why": "verdict 非法: %r" % verdict})
        if verdict == "INCONCLUSIVE":
            rep["inconclusive"].append(vp)
        if st.get("verdict") and st["verdict"] != verdict:
            rep["mismatch"].append({"vp": vp, "vp_state": st["verdict"], "result": verdict})

        ex = r.get("exploration") or {}
        node = ex.get("node_id")
        parent = ex.get("parent") or p.get("parent")
        status = ex.get("status") or ("done" if verdict in ("PASS", "FAIL") else "uncertain")
        card = ex.get("card")
        if card and not os.path.isabs(card):
            card = str(camp / card)
        if not (card and os.path.exists(card)):
            cand = cards / ("%s.md" % node) if node else None
            card = str(cand) if cand and cand.exists() else card

        if not node:
            rep["blocked"].append({"vp": vp, "why": "result.json 缺 exploration.node_id"})
            continue
        if node in existing_nodes:
            rep["skipped_existing"].append(node)
        else:
            rc, out = append_ledger(ledger, node, parent or "root", status, card, vp, a.dry_run)
            if rc == "OK":
                rep["absorbed"].append(node)
                existing_nodes.add(node)
                if not a.dry_run:
                    ledger_rows = load_jsonl(ledger)
            else:
                rep["blocked"].append({"vp": vp, "node": node, "why": out[:200]})

        # ---- facts（按 refs.vp 去重）----
        if a.no_facts or vp in seen_vp:
            continue
        claim = (ex.get("summary") or r.get("summary") or "").strip()
        if not claim:
            claim = "%s: verdict=%s（无 summary）" % (node, verdict)
        kind = "real_machine" if any(str(x).startswith("submit:") for x in (r.get("evidence") or [])) else "local_sim"
        fact = {
            "kind": kind, "fact_id": "auto-%s-%s" % (a.wave, vp), "ts": now_iso(),
            "claim": claim[:300], "strength": "indirect",
            "nodes": [node], "refs": {"vp": vp, "wave": a.wave},
            "verdict": verdict, "prev_hash": prev_hash,
        }
        if a.dry_run:
            rep["facts_added"].append(fact["fact_id"] + "(dry)")
        else:
            line = dumps(fact)
            with facts.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
            prev_hash = hashlib.sha256(line.encode()).hexdigest()[:16]
            rep["facts_added"].append(fact["fact_id"])
        seen_vp.add(vp)

    out = reports / ("absorb-%s.json" % a.wave)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    print("absorb %s%s" % (a.wave, " (dry-run)" if a.dry_run else ""))
    print("  吸收节点 %d / 已存在 %d / 缺 result %d / 未启动 %d"
          % (len(rep["absorbed"]), len(rep["skipped_existing"]),
             len(rep["missing"]), len(rep["not_started"])))
    print("  facts 新增 %d / INCONCLUSIVE %d / 状态不一致 %d / BLOCKED %d"
          % (len(rep["facts_added"]), len(rep["inconclusive"]),
             len(rep["mismatch"]), len(rep["blocked"])))
    if rep["mismatch"]:
        print("  ⚠ 不一致：", ", ".join("%s(%s→%s)" % (m["vp"], m["vp_state"], m["result"])
                                       for m in rep["mismatch"]))
    if rep["not_started"]:
        print("  ⚠ 未启动：", ", ".join(rep["not_started"]))
    if rep["blocked"]:
        for b in rep["blocked"]:
            print("  ✗ %s: %s" % (b.get("vp"), b.get("why")))
    print("  →", out)
    return 0 if not rep["blocked"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
