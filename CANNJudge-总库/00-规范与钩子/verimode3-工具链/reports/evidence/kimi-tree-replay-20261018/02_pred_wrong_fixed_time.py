#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import json, hashlib, math, random, unittest, statistics
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

CASES = ["c0", "c1", "c2", "c3", "c5", "c11"]
FORCE_NO_SIGNAL = True  # 实验：预期非零，但真机结果=基线（零信息）
BASELINE = {"c0": 1.0, "c1": 0.0, "c2": 1.0, "c3": 0.0, "c5": 1.0, "c11": 0.0}
CAUSES = ["write_align32", "read_mn_align", "single_call_not_batch", "write_offset_valid"]

def fp(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]

@dataclass(frozen=True)
class Candidate:
    cid: str
    diff: str
    mechanism: str
    signature: Tuple[float, ...]
    predicted_delta: str
    time_delta_ms: float = 0.0
    cost: float = 1.0
    build_s: float = 60.0
    review_s: float = 180.0
    @property
    def expected_change(self) -> bool:
        return any(abs(x) > 1e-9 for x in self.signature) or abs(self.time_delta_ms) > 1e-9

@dataclass
class Result:
    cid: str; status: str; pr: Dict[str, float]; time_ms: Dict[str, float]
    msg: str = ""; retry_after_s: float = 0.0

@dataclass
class Row:
    trial_id: str; parent_id: Optional[str]; cid: str; status: str; pr_fp: str
    zero_info: bool; predicted_delta: str; mechanism: str; posterior: Dict[str, float]; wall_s: float

@dataclass
class Metrics:
    mode: str; submitted: int = 0; zero_info: int = 0; skipped_zero: int = 0
    dup: int = 0; gate: int = 0; agent: int = 0; wall: float = 0.0
    rows: List[Row] = field(default_factory=list); posterior: Dict[str, float] = field(default_factory=dict)

class Gate:
    @staticmethod
    def allow(c: Candidate):
        if not c.predicted_delta.strip(): return False, "missing_prediction"
        if not c.expected_change: return False, "eig_zero"
        return True, "ok"

class FPDB:
    def __init__(self): self.seen = {}
    @staticmethod
    def canon(s: str) -> str: return "".join(s.split("(")[0].lower().split())
    def key(self, c: Candidate) -> str: return fp({"diff": self.canon(c.diff), "sig": c.signature})
    def known(self, c): return self.seen.get(self.key(c))
    def add(self, c, tid): self.seen[self.key(c)] = tid

class Belief:
    def __init__(self): self.p = {c: 1/len(CAUSES) for c in CAUSES}
    def eig(self, c: Candidate) -> float:
        if not c.expected_change: return 0.0
        support = self.p.get(c.mechanism, 0.03) if c.mechanism in self.p else 0.05
        return (sum(map(abs, c.signature)) + abs(c.time_delta_ms)/1000) * max(support, 0.02)
    def update(self, c: Candidate, r: Result):
        changed = any(abs(r.pr[x]-BASELINE[x]) > 1e-9 for x in CASES) or any(abs(r.time_ms[x]-BASELINE[x]*1000) > 1e-9 for x in CASES)
        like = {}
        for k in CAUSES:
            target = (c.mechanism == k) or (c.mechanism == "single_call_probe" and k == "single_call_not_batch")
            like[k] = self.p[k] * ((0.85 if (c.expected_change == changed) else 0.25) if target else 0.90)
        z = sum(like.values()); self.p = {k: v/z for k, v in like.items()}

class SimPlatform:
    def __init__(self, seed=20261018):
        self.rng = random.Random(seed); self.t = 0.0; self.pool = [31,45,58,72,89,101,112]
    def submit(self, c: Candidate, dynamic=True) -> Result:
        if self.rng.random() < 0.18:
            ra = float(self.rng.choice(self.pool)); self.t += ra if dynamic else 210.0
            return Result(c.cid, "429", {}, {}, "rate limited", ra)
        act = c.signature if not FORCE_NO_SIGNAL else tuple(0.0 for _ in CASES)
        pr = {x: max(0.0, min(1.0, BASELINE[x] + act[i])) for i, x in enumerate(CASES)}
        if c.cid == "solbase_const0": pr["c3"] = 1/3
        tm = {x: 1000*BASELINE[x] + (c.time_delta_ms or 0) for x in CASES}
        self.t += self.rng.uniform(20, 160)
        return Result(c.cid, "DONE", pr, tm, "ok")
    def poll(self, r: Result) -> Result:
        if r.status != "DONE": self.t += self.rng.uniform(10, 40); r.status = "DONE"
        return r

def sig(**kw):
    a = [0.0]*len(CASES)
    for k, v in kw.items(): a[CASES.index(k)] = v
    return tuple(a)

def candidates() -> List[Candidate]:
    z = sig(); out = []
    for i in range(12):
        out.append(Candidate(f"shape_noop_{i}", f"rename/block_{i}", "none", z, "仅改代码形态；预期 pr/time 不变"))
    out += [
        Candidate("combo_align_both", "align write and read offsets", "write_align32", sig(c1=1,c3=1), "同时修写/读对齐：c1 与 c3 应变对", 18),
        Candidate("fix_read_mn_align", "align read offset for m*n", "read_mn_align", sig(c1=1), "c1 对齐但基线 0：怀疑 m*n 读偏移非对齐", 11),
        Candidate("fix_write_align32", "pad/align write offset to 32B", "write_align32", sig(c3=1), "c3 n*k=15 非对齐应变对；c0 对齐不应退化", 8),
        Candidate("solbase_const0", "write solution start for all batches", "single_call_probe", sig(c0=-1,c3=0.334,c5=-1), "solBase 恒0：区分单次调用 vs 按 batch 调用；c3 应约 1/batch", 15),
        Candidate("probe_time_only", "volatile clock probe no pr change", "none", z, "不改语义，只确认 time 曲线；预期 pr 不变但单核 time 显著变化", 240),
        Candidate("fix_write_align32_dup", "pad/align write offset to 32B (same normalized diff)", "write_align32", sig(c3=1), "与 fix_write_align32 同指纹，应被去重"),
        Candidate("crash_oob", "out-of-bounds speculative read", "read_mn_align", sig(), "预期可能 RE；若 RE，msg 可能暴露中间线索", 5),
    ]
    return out

class Explorer:
    def __init__(self, mode: str, seed: int):
        self.mode = mode; self.plat = SimPlatform(seed); self.db = FPDB(); self.belief = Belief()
        self.cs = candidates(); self.m = Metrics(mode); self.seq = 0
    def tid(self):
        self.seq += 1; return f"T{self.seq:03d}"
    def run(self) -> Metrics:
        if self.mode == "current": return self.current()
        return self.opt()
    def current(self):
        for c in self.cs:
            self.m.agent += 1; tid = self.tid()
            r = self.plat.submit(c, False)
            while r.status == "429": r = self.plat.submit(c, False)
            r = self.plat.poll(r)
            zero = not any(abs(r.pr[x]-BASELINE[x]) > 1e-9 for x in CASES)
            self.m.submitted += 1; self.m.zero_info += int(zero)
            self.m.rows.append(Row(tid, None, c.cid, r.status, fp(r.pr), zero, c.predicted_delta, c.mechanism, dict(self.belief.p), self.plat.t))
        self.m.wall = self.plat.t + sum(c.build_s + c.review_s for c in self.cs)
        self.m.posterior = dict(self.belief.p); return self.m
    def opt(self):
        parent = {c.cid: None for c in self.cs}; seen = set(); pending = list(self.cs); N = 0
        while pending and self.m.submitted < 50:
            c = max(pending, key=lambda x: self.belief.eig(x)/x.cost + 0.15*math.sqrt(math.log(max(N,1)+1)))
            pending.remove(c)
            if c.cid in seen: self.m.dup += 1; continue
            ok, why = Gate.allow(c)
            if not ok:
                self.m.gate += 1; self.m.skipped_zero += int(why == "eig_zero"); continue
            if self.db.known(c): self.m.dup += 1; continue
            tid = self.tid(); self.m.agent += 1
            r = self.plat.submit(c, True); rn = 0
            while r.status == "429":
                rn += 1; self.m.rows.append(Row(f"{tid}r{rn}", parent[c.cid], c.cid, "429", "", False, c.predicted_delta, c.mechanism, dict(self.belief.p), self.plat.t))
                r = self.plat.submit(c, True)
            r = self.plat.poll(r); seen.add(c.cid); N += 1; self.m.submitted += 1; self.db.add(c, tid)
            zero = not any(abs(r.pr[x]-BASELINE[x]) > 1e-9 for x in CASES)
            self.m.zero_info += int(zero); self.belief.update(c, r)
            self.m.rows.append(Row(tid, parent[c.cid], c.cid, r.status, fp(r.pr), zero, c.predicted_delta, c.mechanism, dict(self.belief.p), self.plat.t))
            if not zero:
                for s in pending:
                    if s.mechanism == c.mechanism and s.expected_change: parent[s.cid] = tid
        self.m.wall = self.plat.t + sum(c.build_s + c.review_s for c in self.cs if Gate.allow(c)[0])
        self.m.posterior = dict(self.belief.p); return self.m

def simulate(seed=20261018):
    return {"current": Explorer("current", seed).run(), "optimized": Explorer("optimized", seed).run(), "n": len(candidates())}

class Test(unittest.TestCase):
    def test_ok(self):
        r = simulate(7); a, b = r["current"], r["optimized"]
        self.assertEqual(a.submitted, r["n"]); self.assertLessEqual(b.submitted, 50)
        self.assertLessEqual(b.zero_info, a.zero_info); self.assertLessEqual(b.agent, a.agent); self.assertLess(b.wall, a.wall)
        self.assertFalse(Gate.allow([c for c in candidates() if c.cid == "shape_noop_0"][0])[0])

def write(base: Path, r, n):
    base.mkdir(parents=True, exist_ok=True)
    s = {"note": "sandbox virtual-clock replay; not real canjudge", "candidates": n,
         "current": {k: v for k, v in asdict(r["current"]).items() if k != "rows"},
         "optimized": {k: v for k, v in asdict(r["optimized"]).items() if k != "rows"},
         "improvement": {"sub": r["current"].submitted-r["optimized"].submitted, "zero": r["current"].zero_info-r["optimized"].zero_info,
                         "agent": r["current"].agent-r["optimized"].agent, "wall_s": round(r["current"].wall-r["optimized"].wall, 2)}}
    (base/"summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    with (base/"ledger_optimized.jsonl").open("w", encoding="utf-8") as f:
        for x in r["optimized"].rows: f.write(json.dumps(asdict(x), ensure_ascii=False)+"\n")
    (base/"tree_edges.txt").write_text("\n".join(f"{x.parent_id} -> {x.trial_id} [{x.cid}{'' if x.zero_info else ' *'}]" for x in r["optimized"].rows if x.parent_id)+"\n", encoding="utf-8")

if __name__ == "__main__":
    r = simulate(); write(Path("results"), r, r["n"]); unittest.main(argv=["x"], exit=False)
    rows = []
    for seed in range(50):
        x = simulate(seed); a, b = x["current"], x["optimized"]
        assert b.submitted <= 50 and b.zero_info <= a.zero_info and b.agent <= a.agent and b.wall < a.wall
        rows.append({"seed": seed, "cur_zero": a.zero_info, "opt_zero": b.zero_info, "agent_cut": a.agent-b.agent, "wall_cut_s": round(a.wall-b.wall, 2)})
    agg = {"seeds": 50, "cur_zero_mean": statistics.mean(x["cur_zero"] for x in rows), "opt_zero_mean": statistics.mean(x["opt_zero"] for x in rows),
           "agent_cut_mean": statistics.mean(x["agent_cut"] for x in rows), "wall_cut_mean_s": statistics.mean(x["wall_cut_s"] for x in rows),
           "min_wall_cut_s": min(x["wall_cut_s"] for x in rows), "max_wall_cut_s": max(x["wall_cut_s"] for x in rows), "assertions": "passed"}
    Path("results/robustness.json").write_text(json.dumps({"aggregate": agg, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=2))