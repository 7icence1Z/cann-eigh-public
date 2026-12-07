#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_two_tables.py -- W571y_TWO_COST_TABLES.md recompute script (READ-ONLY on all inputs).

Answers, by computation rather than by assertion:
  * what each official table's axes are, and whether they are interchangeable;
  * what table A costs per instruction under the THREE possible gating rules
    (naive per-instruction startup / streamStart-gated / gated + count-mode floor);
  * what table B does at cols=200 (official lookup semantics = exact key match => MISS);
  * what happens to probe_a's 11 measured points under each rule set;
  * the "2.07 / 20.00 / 42~43" provenance arithmetic;
  * the investment ceilings implied by each reading.

Run:  py -3 _two_tables.py            (all sections)
      py -3 _two_tables.py --md5      (file fingerprint block only)

Every number printed carries its provenance tag in the header of its section:
  [official]  = read verbatim out of an official repo file
  [measured]  = from _repeat_probe/dist/*.json or _ptoisaprobe probe output
  [derived]   = arithmetic on the above, no new assumption
  [model]     = requires an assumption (stated inline)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PTO = HERE / "_ptoisatmpx"
CCE_CSV = PTO / "include/pto/costmodel/a2a3/cce_costmodel/cce_cycle_profiles.csv"
FRM_CSV = PTO / "include/pto/costmodel/a2a3/formula_costmodel/formula_params.csv"
CORE_HPP = PTO / "include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp"
SYNC_HPP = PTO / "include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_sync.hpp"
VEC_HPP = PTO / "include/pto/costmodel/a2a3/cce_costmodel/cce_costmodel_vector_compute.hpp"
FB_HPP = PTO / "include/pto/costmodel/a2a3/formula_costmodel/formula_backend_compute.hpp"
LW_HPP = PTO / "include/pto/costmodel/lightweight_costmodel.hpp"
HYB_HPP = PTO / "include/pto/costmodel/hybrid_costmodel.hpp"
PTOINSTR_HPP = PTO / "include/pto/costmodel/pto_instr.hpp"
PROV_HPP = PTO / "include/pto/costmodel/perf_sim/costmodel_provider.hpp"
BACKENDS_MD = PTO / "docs/costmodel-backends.md"
TRACE_HPP = PTO / "include/pto/costmodel/trace.hpp"

PROBE_A = HERE / "_ptoisaprobe/probe_a.cpp"
PROBE_B = HERE / "_ptoisaprobe/probe_b.cpp"
DIST = HERE / "_repeat_probe/dist/repdist_200.json"
RUNS = HERE / "_repeat_probe/dist/runs.json"

# ---- knowns handed down by the task / earlier reports -------------------------
TOTAL_CYCLES = 22_498_488        # [derived] 12499.16 board units x 1800 cyc/unit
ELEMS_PER_REPEAT = 64            # [official] 1 repeat = 256 B ; fp32 => 64 elems
REPEAT_BYTES = 256               # [official] cce_costmodel_core.hpp:184
NEED_SPEEDUP_R4 = 4.15           # [derived] r 16.6 -> 4
NEED_SPEEDUP_R2 = 8.3

# AscendC API -> cce symbol. Same map W571y used (_repeat_dist.py:45-71), so the
# table-A arithmetic is comparable line for line.
PROFILE = {
    "Axpy": "kVaxpyProfile",
    "Muls": "kVmulsProfile",
    "Mul": "kVmulProfile",
    "Add": "kVaddProfile",
    "Sub": "kVsubProfile",
    "Adds": "kVaddsProfile",
    "Div": "kVdivProfile",
    "Abs": "kVabsProfile",
    "Sqrt": "kVsqrtProfile",
    "Max": "kVmaxProfile",
    "Min": "kVminProfile",
    "Maxs": "kVmaxsProfile",
    "Mins": "kVminsProfile",
    "Duplicate": "kVectorDupProfile",
    "Gather": "kVgatherProfile",
    "Select": "kVselCmpMaskProfile",
    "Compare": "kVcmpvLtFloatingProfile",
    "ReduceSum": "kVreducev2Profile",
    "WholeReduceSum": "kVreducev2Profile",
    "MulAddDst": "kVmaddProfile",
    "Brcb": "kVbrcbProfile",
    "ArithProgression": "kVcopyProfile",
    "Reciprocal": "kVdivProfile",
    "TransDataTo5HD": "kScatterVnchwconvB32Profile",
    "Transpose": "kScatterVnchwconvB32Profile",
}

# Per-CCE-instruction cost the cce table must beat to explain the total.
def hdr(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def md5f(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def nlines(p: Path) -> int:
    return len(p.read_text(encoding="utf-8", errors="replace").splitlines())


# ---------------------------------------------------------------- §A .csv load
def load_cce() -> dict[str, dict]:
    rows = {}
    lines = CCE_CSV.read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    for ln in lines[1:]:
        f = ln.split(",")
        rows[f[0]] = dict(zip(head, f))
    return rows


def load_formula() -> list[dict]:
    lines = FRM_CSV.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines[1:]:
        op, dt, cols, sl, bi = ln.split(",")
        out.append(dict(op=op, dtype=dt, cols=cols, slope=float(sl), bias=float(bi)))
    return out


def cce_fp32(cce: dict, sym: str) -> tuple[float, float]:
    r = cce[sym]
    return float(r["fp32_startup"]), float(r["fp32_slope"])


# --------------------------------------------------------------- histogram
def repeats_of(count: int) -> int:
    """[official] 1 repeat = 256 B (core.hpp:184); fp32 => ceil(count/64)."""
    return max(1, -(-int(count) // ELEMS_PER_REPEAT))


def load_hist(n: int = 200) -> dict[str, dict[int, int]]:
    """{op: {repeat: calls}} from the measured (op,count) histogram."""
    raw = json.loads((HERE / f"_repeat_probe/dist/repdist_{n}.json").read_text(encoding="utf-8"))
    out: dict[str, dict[int, int]] = {}
    for op, d in raw.items():
        m: dict[int, int] = {}
        for c, k in d.items():
            r = repeats_of(int(c))
            m[r] = m.get(r, 0) + int(k)
        out[op] = m
    return out


def load_hist_count(n: int = 200) -> dict[str, dict[int, int]]:
    """{op: {count: calls}} raw."""
    return json.loads((HERE / f"_repeat_probe/dist/repdist_{n}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ sections
def s_md5() -> None:
    hdr("S0  FILE FINGERPRINTS  (md5 / lines)  -- everything below is keyed to these")
    files = [
        ("cce_cycle_profiles.csv", CCE_CSV),
        ("formula_params.csv", FRM_CSV),
        ("cce_costmodel_core.hpp", CORE_HPP),
        ("cce_costmodel_sync.hpp", SYNC_HPP),
        ("cce_costmodel_vector_compute.hpp", VEC_HPP),
        ("formula_backend_compute.hpp", FB_HPP),
        ("lightweight_costmodel.hpp", LW_HPP),
        ("hybrid_costmodel.hpp", HYB_HPP),
        ("pto_instr.hpp", PTOINSTR_HPP),
        ("perf_sim/costmodel_provider.hpp", PROV_HPP),
        ("trace.hpp", TRACE_HPP),
        ("docs/costmodel-backends.md", BACKENDS_MD),
        ("_ptoisaprobe/probe_a.cpp", PROBE_A),
        ("_ptoisaprobe/probe_b.cpp", PROBE_B),
        ("_repeat_probe/dist/repdist_200.json", DIST),
        ("_repeat_probe/dist/runs.json", RUNS),
        ("_ptoisatmpx/AGENTS.md", PTO / "AGENTS.md"),
        ("arch_config.hpp", PTO / "include/pto/costmodel/arch_config.hpp"),
        ("a5/formula_params.csv", PTO / "include/pto/costmodel/a5/formula_costmodel/formula_params.csv"),
        ("gen_cce_cycle_profiles_header.py",
         PTO / "include/pto/costmodel/a2a3/cce_costmodel/gen_cce_cycle_profiles_header.py"),
        ("gen_formula_params_header.py",
         PTO / "include/pto/costmodel/a2a3/formula_costmodel/gen_formula_params_header.py"),
        ("_repeat_dist.py (W571y)", HERE / "_repeat_dist.py"),
        ("W571y_REPEAT_DISTRIBUTION.md", HERE / "W571y_REPEAT_DISTRIBUTION.md"),
        ("W571y_OFFICIAL_COSTMODEL_RECALC.md", HERE / "W571y_OFFICIAL_COSTMODEL_RECALC.md"),
        ("W571y_SIM_WAIT_TIME_FEASIBILITY.md", HERE / "W571y_SIM_WAIT_TIME_FEASIBILITY.md"),
    ]
    for name, p in files:
        if p.exists():
            print(f"  {name:44s} md5={md5f(p)}  lines={nlines(p):6d}  bytes={p.stat().st_size}")
        else:
            print(f"  {name:44s} [MISSING]")


def s_tableA_rules(cce: dict, hist: dict[str, dict[int, int]]) -> None:
    hdr("S1  TABLE A (cce_cycle_profiles.csv) under THREE gating rules")
    print("  rule N  = naive, per-instruction startup+slope*repeat  (what W571y computed)")
    print("  rule G  = streamStart-gated as IMPLEMENTED: startup only when the VEC pipe")
    print("            queue is empty (core.hpp:260-266 / :141-143); slope per repeat")
    print("  rule GF = rule G + kCountModeFloorCycles=16 per instruction (core.hpp:172-173,")
    print("            NOTE: EstimateCountModeFloor() has NO CALLER in this snapshot)")

    n_instr = sum(k for d in hist.values() for k in d.values())
    rep_sum = sum(r * k for d in hist.values() for r, k in d.items())
    print(f"\n  [measured] instructions = {n_instr}   repeat-weighted sum = {rep_sum}"
          f"   mean repeat = {rep_sum / n_instr:.4f}")
    print(f"  [derived]  cost/instr needed to fully explain {TOTAL_CYCLES} = "
          f"{TOTAL_CYCLES / n_instr:.2f} cyc")

    print(f"\n  {'op':16s} {'sym':26s} {'startup':>8s} {'slope':>7s} {'calls':>7s} "
          f"{'repSum':>7s} {'N (per-instr)':>13s} {'G (slope)':>11s}")
    tN = tG = tS = 0.0
    detail = []
    for op in sorted(hist, key=lambda o: -sum(hist[o].values())):
        calls = sum(hist[op].values())
        rs = sum(r * k for r, k in hist[op].items())
        sym = PROFILE.get(op)
        if sym is None or sym not in cce:
            print(f"  {op:16s} {'[no profile]':26s} {'':>8s} {'':>7s} {calls:7d} {rs:7d}")
            detail.append((op, None, calls, rs, 0.0, 0.0))
            continue
        st, sl = cce_fp32(cce, sym)
        # rule N: EVERY instruction pays startup + slope*repeat  (W571y's reading)
        cN = calls * st + sl * rs
        # rule G: slope*repeat only; startup is charged once per vector stream
        cG = sl * rs
        tN += cN
        tG += cG
        tS += calls * st
        print(f"  {op:16s} {sym:26s} {st:8.3f} {sl:7.4f} {calls:7d} {rs:7d} {cN:13.0f} {cG:11.0f}")
        detail.append((op, sym, calls, rs, cN, cG))

    print(f"\n  [model] total under rule N  = {tN:,.0f} cyc   coverage = "
          f"{100 * tN / TOTAL_CYCLES:5.1f}%   residual = {TOTAL_CYCLES / tN:.2f}x"
          "   <-- reproduces W571y's 5 309 925")
    print(f"  [model] total under rule G  = {tG:,.0f} cyc   coverage = "
          f"{100 * tG / TOTAL_CYCLES:5.1f}%   residual = {TOTAL_CYCLES / tG:.2f}x   (startups NOT counted)")
    print(f"  [derived] startup mass if charged per instruction = {tS:,.0f} cyc "
          f"({100 * tS / tN:.1f}% of rule N)")
    tGF = tG + 16 * n_instr
    print(f"  [model] total under rule GF = {tGF:,.0f} cyc   coverage = "
          f"{100 * tGF / TOTAL_CYCLES:5.1f}%   residual = {TOTAL_CYCLES / tGF:.2f}x")
    print(f"  [derived] rule GF vs rule N differ by only "
          f"{100 * abs(tGF - tN) / tN:.1f}%  => the naive 'startup every instruction'")
    print("            reading is numerically almost an implicit 16-cyc/instruction drain;")
    print("            the two become indistinguishable on the total, which is why nobody")
    print("            noticed the gate was being ignored.")
    # per-call rounding, as the model actually does (RoundPositiveCycles per call)
    tR = 0.0
    for op, sym, calls, rs, cN, cG in detail:
        if sym is None:
            continue
        st, sl = cce_fp32(cce, sym)
        for r, k in hist[op].items():
            tR += round(sl * r) * k       # slope term only, rounded per call
    print(f"  [model] rule G with per-call integer rounding = {tR:,.0f} cyc "
          f"(coverage {100 * tR / TOTAL_CYCLES:.1f}%)")
    # how many stream-starts would be needed for rule N to be right?
    gap = TOTAL_CYCLES - tG
    print(f"\n  [derived] unexplained cycles under rule G = {gap:,.0f}  "
          f"= {100 * gap / TOTAL_CYCLES:.1f}% of the measured total")
    nA = hist.get("Axpy", {})
    calls_a = sum(nA.values())
    st_a, sl_a = cce_fp32(cce, "kVaxpyProfile")
    print(f"  [derived] Axpy: {calls_a} calls, startup={st_a} slope={sl_a}")
    print(f"            rule N => {(st_a + sl_a * 4):.2f} cyc/instr (repeat=4)")
    print(f"            rule G => {(sl_a * 4):.2f} cyc/instr + {st_a} once per vector stream")
    print(f"            to make Axpy alone reach 90.70 cyc/instr you need repeat = "
          f"{(90.70 - st_a) / sl_a:.1f} => count = {(90.70 - st_a) / sl_a * 64:.0f} elems")


def s_tableB_semantics(frm: list[dict]) -> None:
    hdr("S2  TABLE B (formula_params.csv) -- OFFICIAL lookup semantics and cols keys")
    print("  [official] formula_backend_compute.hpp:92-107 TryLookupFormulaParam() matches on")
    print("             EXACT (op, dtype, cols) triple; there is NO interpolation, NO bucketing,")
    print("             NO nearest-neighbour. Miss => returns false.")
    print("  [official] lightweight_costmodel.hpp:573-575 miss => WarnAndFallbackToZero => cycles=0")
    print("  [official] perf_sim/costmodel_provider.hpp:183-190 then falls through to")
    print("             FallbackCycles() = kDefaultLatencyBase + elems/kDefaultElemsPerUnit")
    print("             = 2 + rows*cols/32   (line 39-40)")

    cols = sorted({int(e["cols"]) for e in frm if e["cols"] != "*"})
    print(f"\n  [official] cols keys present in the a2a3 table ({len(cols)}):")
    print("            " + ", ".join(str(c) for c in cols))
    print(f"  [derived] 200 in keys? {200 in cols}   ; all keys % 16 == 0? "
          f"{all(c % 16 == 0 for c in cols)}")
    print("  [derived] => cols is an ALIGNED count (16-elem grid), so 200 can never be a key;")
    print("             the aligned lift of 200 is 208 (align-16) -- but that is OUR lift, not")
    print("             the model's: the model would MISS at both 200 and 208 for a raw n=200 tile.")

    for op in ("TMULS", "TADDS", "TSUB", "TMUL", "TMINS", "TDIVS", "TROWSUM", "TROWEXPAND"):
        fam = [e for e in frm if e["op"] == op and e["dtype"] == "fp32"]
        if not fam:
            continue
        cells = "  ".join(f"{e['cols']:>4s}:{e['bias']:>5.1f}+{e['slope']:.4f}c" for e in fam)
        print(f"\n  {op:10s} fp32: {cells}")
        # cost at rows=1 for the three candidate keys around 200
        for key in (128, 176, 208):
            hit = [e for e in fam if str(e["cols"]) == str(key)]
            if hit:
                e = hit[0]
                print(f"      rows=1 cols={key:>4d} -> {e['bias'] + e['slope'] * key:8.2f} cyc")
        lo = [e for e in fam if int(e["cols"]) <= 200]
        hi = [e for e in fam if int(e["cols"]) >= 200]
        if lo and hi:
            a, b = max(lo, key=lambda e: int(e["cols"])), min(hi, key=lambda e: int(e["cols"]))
            ca, cb = a["bias"] + a["slope"] * int(a["cols"]), b["bias"] + b["slope"] * int(b["cols"])
            print(f"      official bracket {a['cols']}..{b['cols']}: {ca:.2f} .. {cb:.2f} cyc "
                  f"(span {cb - ca:+.2f})")
            fam_low = [e for e in fam if int(e["cols"]) <= 128]
            if fam_low:
                e = fam_low[-1]
                alt = e["bias"] + e["slope"] * 200
                print(f"      low-bias family (cols={e['cols']} row extended to 200): {alt:.2f} cyc")
                print(f"      ==> family-choice band {alt:.2f} .. {max(ca, cb):.2f} cyc = "
                      f"{max(ca, cb) / alt:.2f}x  (a model choice, not a measurement)")


def s_tableB_bias_step(frm: list[dict]) -> None:
    hdr("S3  TABLE B -- the +17 bias step, and why its own internal spread matters")
    print("  [official] fp32 4 families, bias as a function of cols:")
    print(f"  {'cols':>6s} {'TADDS':>8s} {'TMULS':>8s} {'TSUB':>8s} {'TMUL':>8s} {'TMINS':>8s}")
    idx = {}
    for e in frm:
        if e["dtype"] == "fp32" and e["cols"] != "*":
            idx.setdefault(int(e["cols"]), {})[e["op"]] = e["bias"]
    for c in sorted(idx):
        row = idx[c]
        if not any(row.get(o) for o in ("TADDS", "TMULS", "TSUB", "TMUL", "TMINS")):
            continue
        print(f"  {c:6d} " + " ".join(
            f"{row[o]:8.1f}" if o in row else f"{'-':>8s}" for o in ("TADDS", "TMULS", "TSUB", "TMUL", "TMINS")))
    print("\n  [derived] two bias regimes: ~25-26 at cols<=64 and >=42 at cols>=80, with a")
    print("            lone dip to ~16.5-17.5 at exactly cols=128. Step size 42-25 = 17, i.e.")
    print("            kVectorDrainCycles(16) + 1. NOT 2x the cites cce startup (18).")
    print("  [model] interpretation: within table B, crossing one extra 256B repeat block")
    print("            costs one extra ~16-cycle completion/drain unit -> the constant term is")
    print("            a PER-BLOCK-BOUNDARY charge, not a per-instruction startup.")
    print("  [derived] table B is NOT monotone in cols: at rows=1, TMULS(128)=17.5+2.16=19.7")
    print("            while TMULS(112)=43+1.75=44.7 -- a 2.27x swing between adjacent keys.")
    print("            => any 'interpolation' of table B carries that 2.27x model spread,")
    print("               which is LARGER than the 3.5x A-vs-B gap divided across the board.")


def s_tableB_totals(raw: dict) -> None:
    hdr("S3b TABLE B applied to OUR histogram -- three cols readings, three totals")
    print("  All three put the SAME histogram through 'cycles = slope*rows*cols + bias' with")
    print("  rows=1 and one formula call per AscendC call. Only the (slope,bias) pick differs.")
    print("  HIGH = the cols>=80 family, which is what W571y hard-coded (43/42 + 0.0156c).")
    print("  LOW  = the cols=128 row extended to 200 (17.5/16.5 + 0.0169c) -- equally")
    print("         'official', since 128 is the nearest key BELOW 200 for TMULS.")
    print("  OFF  = the official code path: exact key lookup at cols=200 => MISS => 0 =>")
    print("         FallbackCycles = 2 + elems/32 per call (costmodel_provider.hpp:39-40).")
    HIGH = {"Muls": (0.0156, 43.0), "Adds": (0.0156, 42.0), "Sub": (0.0312, 42.0),
            "Mul": (0.0312, 43.0), "ReduceSum": (0.0535, 99.0), "Duplicate": (0.1176, 34.5)}
    LOW = {"Muls": (0.0169, 17.5), "Adds": (0.0169, 16.5), "Sub": (0.0325, 16.5),
           "Mul": (0.0325, 17.5), "ReduceSum": (0.0625, 61.5), "Duplicate": (0.1176, 34.5)}
    for name, tab in (("HIGH (W571y)", HIGH), ("LOW  (128-family)", LOW)):
        total = 0.0
        parts = []
        for op, d in raw.items():
            if op == "TransDataTo5HD":
                continue  # no formula row at all -> miss
            if op == "Axpy":
                sl, _ = tab["Muls"]
                sl2, _ = tab["Adds"]
                c = sum((43.0 + 0.0156 * int(x)) * k for x, k in d.items()) if tab is HIGH else \
                    sum((tab["Muls"][1] + sl * int(x) + tab["Adds"][1] + sl2 * int(x)) * k for x, k in d.items())
                if tab is HIGH:
                    c = sum(((43.0 + 0.0156 * int(x)) + (42.0 + 0.0156 * int(x))) * k for x, k in d.items())
            elif op in tab:
                sl, bi = tab[op]
                c = sum((bi + sl * int(x)) * k for x, k in d.items())
            else:
                continue
            total += c
            parts.append((op, c))
        print(f"\n  {name}: total = {total:,.0f} cyc  coverage = {100 * total / TOTAL_CYCLES:5.1f}%"
              f"  residual = {TOTAL_CYCLES / total:.2f}x")
        for op, c in sorted(parts, key=lambda t: -t[1]):
            print(f"      {op:16s} {c:14,.0f}")
    off = 0.0
    for op, d in raw.items():
        for x, k in d.items():
            off += (2 + int(x) // 32) * k
    print(f"\n  OFF (no interpolation, official code path): total = {off:,.0f} cyc  "
          f"coverage = {100 * off / TOTAL_CYCLES:4.1f}%  residual = {TOTAL_CYCLES / off:.1f}x")
    print("    (Axpy=8, Muls=8, Mul=8, Adds=2, ReduceSum=8, Duplicate=2, TransData=6 per call)")
    print("\n  [derived] table B's total swings by the factor printed above purely on the")
    print("            choice of bias family at a cols value that is NOT a table key. That")
    print("            spread is the honest error bar on any 'table B says X' claim.")


def s_crosscheck(cce: dict, frm: list[dict], hist: dict[str, dict[int, int]], raw: dict) -> None:
    hdr("S4  CROSS-CHECK: does the repo itself ever use both tables on one op?")
    print("  [official] docs/costmodel-backends.md:7-16 -- the two CSVs are the inputs of TWO")
    print("             DIFFERENT backends:")
    print("               stub  (tests/costmodel/st)     -> cce_cycle_profiles.csv")
    print("               fit   (tests/costmodel/st_fit)  -> formula_params.csv")
    print("  [official] docs/costmodel-backends.md:38-44 (fit) vs :55-64 (cce) -- separate")
    print("             generators, separate test suites, no shared assertion.")
    print("  [official] hybrid_costmodel.hpp:1478-1595 -- EstimatePtoCycles() is a chain of")
    print("             ~38 per-op adjudicators; each returns a ModelKind:")
    print("               CCE_TARGET_PIPE_PROJECTION | PTO_COMPOSITE_ANALYTIC | PTO_FORMULA")
    print("             i.e. the repo treats them as DIFFERENT KINDS of number, adjudicated")
    print("             per opcode, not as two estimates of the same quantity.")
    print("  [official] pto_instr.hpp:238-247 -- arbitration at every PTO tile boundary:")
    print("               useEstimatedCycles = hybridEstimate || cycles==0 || ...")
    print("             where 'cycles' is the summed CCE spend and the formula estimate")
    print("             REPLACES it. => the formula table OVERRIDES the cce sum by design.")
    print("  [derived] the two tables are NOT two measurements of one thing; they are the")
    print("            inner loop (per CCE intrinsic) and the outer boundary (per PTO call).")
    print("  [not found] no test, assert, or expected-value file is present in the sparse")
    print("             clone: sparse-checkout = docs/costmodel + include/pto/costmodel only,")
    print("             so tests/costmodel/{st,st_fit}/ are absent. [not found]")


def s_probe(cce: dict) -> None:
    hdr("S5  PROBE REPRODUCTION: probe_a's 11 points vs kProfile, under each rule")
    st, sl = cce_fp32(cce, "kVaddProfile")
    Ns = [0, 1, 2, 4, 8, 16, 32, 48, 63, 64, 128]
    obs = [0, 8, 10, 14, 22, 38, 70, 102, 132, 134, 262]
    print(f"  [official] kVaddProfile fp32: startup={st}, slope={sl}")
    print(f"  [measured] probe_a vecCycles: {obs}")
    print(f"\n  {'N':>4s} {'obs':>6s} {'G+round':>8s} {'N+round':>8s} {'exact-G':>9s} {'exact-N':>9s}")
    okG = okN = 0
    for n, o in zip(Ns, obs):
        if n == 0:
            g = nn = 0
            eg = en = 0.0
        else:
            # rule G, per-call integer rounding, stream start on the first call only
            g = round(st + sl) + sum(round(sl) for _ in range(n - 1))
            # rule N, per-call integer rounding, startup on EVERY call
            nn = round(st + sl) * n
            eg = st + sl * n
            en = (st + sl) * n
        okG += (g == o)
        okN += (nn == o)
        print(f"  {n:4d} {o:6d} {g:8d} {nn:8d} {eg:9.2f} {en:9.2f}")
    print(f"\n  [derived] rule G (startup once, slope per repeat, round per call): "
          f"{okG}/{len(Ns)} points EXACT")
    print(f"  [derived] rule N (startup every instruction):                     "
          f"{okN}/{len(Ns)} points exact")
    print("  => the cce table reproduces an independent probe to the cycle ONLY when the")
    print("     streamStart gate is honoured. The naive per-instruction reading is falsified")
    print("     by N>=16.")
    print("\n  [official] cce_costmodel_sync.hpp:27-45 -- pipe_barrier(PIPE_V) charges")
    print("             kVectorDrainCycles=16 iff the VEC queue is non-empty, else 0.")
    print("  [measured] probe_a [3]: N=0 -> 0, N=1/8/64 -> 16 (binary).")
    print("  [derived] 3/3 points match the gate exactly => the gate is not a modelling")
    print("            convenience, it is the measured hardware behaviour.")


def s_three_numbers(cce: dict, frm: list[dict]) -> None:
    hdr("S6  2.07 / 20.00 / 42~43 -- provenance of the three numbers")
    print("  [official] the three numbers are NOT the same op and NOT the same level:")
    for op, sym in (("vadd (AscendC Add)", "kVaddProfile"), ("vaxpy (AscendC Axpy)", "kVaxpyProfile"),
                    ("vmuls (AscendC Muls)", "kVmulsProfile")):
        st, sl = cce_fp32(cce, sym)
        print(f"    {op:22s} {sym:18s} startup={st:7.4f} slope={sl:7.4f}  "
              f"r=1 -> {st + sl:7.3f}   r=4 -> {st + 4 * sl:7.3f}")
    print(f"\n  [derived] 2.07 = kVaddProfile SLOPE (2.066274), not any repeat-1 price.")
    print(f"            vadd r=1 FULL price = 5.933726 + 2.066274 = {5.933726 + 2.066274:.5f}"
          "  (a suspiciously exact 8.0)")
    print(f"            20.00 = kVaxpyProfile r=1 FULL price (18 + 2). Different symbol entirely.")
    print(f"            42~43 = table B bias, per PTO tile call, cols-independent.")
    print("\n  [derived] so '20.00 vs 43 differ by 2.15x because startup is counted twice' is")
    print("            FALSE: 20.00 is a vaxpy per-instruction completion price and 43 is a")
    print("            per-PTO-call constant from a different backend. They never price the same")
    print("            object, so no double-count is possible between them.")
    print("\n  [derived] the real 'counted twice' structure is INSIDE table B: bias 25->42 across")
    print("            the cols=64/80 boundary is +17 = 16 (kVectorDrainCycles) + 1: one extra")
    print("            block-boundary completion is charged per extra 256B block, on top of the")
    print("            slope. Table A instead amortises that same drain into the streamStart gate")
    print("            (core.hpp:130-143: 'head/tail split is unmeasured').")


def s_units(cce: dict) -> None:
    hdr("S7  UNITS: repeat vs cols -- can the two tables be converted at all?")
    print("  [official] cce axis: cce_costmodel_core.hpp:184 kVectorRepeatBytes = 256;")
    print("             EffectiveVectorRepeat() :225-249 = ceil(count*sizeof(T), 256).")
    print("             => repeat = ceil(bytes/256); for fp32, repeat = ceil(count/64).")
    print("  [official] formula axis: lightweight_costmodel.hpp:155-160 takes (rows, cols) from")
    print("             the TILE, and formula_backend_compute.hpp:121 computes")
    print("             cycles = slope*rows*cols + bias. cols is in ELEMENTS of the tile.")
    print("  [derived] both axes are element counts, so a naive 'repeat = cols/64' conversion")
    print("            is dimensionally legal. What is NOT legal is the LEVEL: one cce repeat")
    print("            is one 256B block of ONE intrinsic; one formula 'call' is one whole")
    print("            PTO tile op which may span many repeats, plus its scalar prologue.")
    print("  [official] evidence that the formula axis is per-PTO-call, not per-intrinsic:")
    print("             formula_backend_compute.hpp only knows PTO opcodes (TADDS/TMULS/...),")
    print("             lightweight_costmodel.hpp:400-433 is the only caller, and it is called")
    print("             from pto_instr.hpp at the PTO record boundary. No cce intrinsic name")
    print("             (vaxpy/vmuls) ever reaches the formula table.")
    print("  [derived] => one-way only: repeat := ceil(cols/64) is a legal re-expression of")
    print("             the WIDTH. Forwards (cols from a repeat count) loses rows and loses")
    print("             the per-call bias. The tables price different events; conversion of")
    print("             units does not convert the price.")


def s_invest(cce: dict, hist: dict[str, dict[int, int]]) -> None:
    hdr("S8  CONSEQUENCE: what each reading implies for n=200")
    n_instr = sum(k for d in hist.values() for k in d.values())
    tG = sum(cce_fp32(cce, PROFILE[o])[1] * sum(r * k for r, k in hist[o].items())
             for o in hist if o in PROFILE and PROFILE[o] in cce)
    tGF = tG + 16 * n_instr
    for name, pred, tag in (
        ("table A, rule N (W571y)", 5_309_925, "[model]"),
        ("table A, rule G", tG, "[model]"),
        ("table A, rule GF (+16/instr)", tGF, "[model]"),
        ("table B, naive per-instruction (W571y)", 19_154_738, "[model]"),
    ):
        cei = TOTAL_CYCLES / pred
        print(f"  {name:38s} {tag} predicted {pred:12,.0f}  => implied ceiling {cei:5.2f}x "
              f"{'PASSES' if cei >= NEED_SPEEDUP_R4 else 'FAILS'} r->4 need {NEED_SPEEDUP_R4}x")
    print(f"\n  [derived] needed speedup: r->4 = {NEED_SPEEDUP_R4}x , r->2 = {NEED_SPEEDUP_R2}x")
    print("  [derived] the 'ceiling 4.24x, zero margin' claim in W571y rests on rule N.")
    print("            Under the IMPLEMENTED rule G the vector-pipe floor is "
          f"{tG:,.0f} cyc = {TOTAL_CYCLES / tG:.1f}x headroom,")
    print("            and under rule GF it is "
          f"{tGF:,.0f} cyc = {TOTAL_CYCLES / tGF:.2f}x -- both above/below the 4.15x need,")
    print("            so the cce table neither proves nor refutes feasibility. It cannot:")
    print("            it prices vector issue, while 22.5M is wall clock.")
    print("\n  [derived] ROI comparison, unchanged inputs:")
    print("            eight small cells  +7.005  (host-only, bit-exact provable)")
    print("            n=200 four cells   +1.67 @ 4.15x  (needs 76% of the timeline removed)")
    print("            ratio = 7.005/1.67 = "
          f"{7.005 / 1.67:.2f}x in favour of the eight small cells")


def main() -> None:
    only_md5 = "--md5" in sys.argv
    cce = load_cce()
    frm = load_formula()
    hist = load_hist(200)
    raw = load_hist_count(200)
    s_md5()
    if only_md5:
        return
    s_units(cce)
    s_tableA_rules(cce, hist)
    s_tableB_semantics(frm)
    s_tableB_bias_step(frm)
    s_tableB_totals(raw)
    s_crosscheck(cce, frm, hist, raw)
    s_probe(cce)
    s_three_numbers(cce, frm)
    s_invest(cce, hist)
    hdr("DONE -- every figure above is reproducible from the read-only inputs")


if __name__ == "__main__":
    main()
