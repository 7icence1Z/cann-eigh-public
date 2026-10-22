#!/usr/bin/env python3
"""L-20: 从 evidence/case-*.log 解析本轮实跑结果，生成 cases-summary.json。"""
import json
import pathlib
import re

INST = pathlib.Path("/home/wzh/go/verimode3/instances/L-20")
EV = INST / "evidence"

CASES = [
    ("n1", "n=1", ["--m=64", "--n=1", "--k=4"]),
    ("k1", "k=1", ["--m=96", "--n=48", "--k=1"]),
    ("mn64", "m=n=64", ["--m=64", "--n=64", "--k=4"]),
    ("batch3", "batch=3", ["--m=64", "--n=32", "--k=4", "--batch=3"]),
]

RES_RE = re.compile(
    r"\[result\] attempt=(\d+) wall_ms=([\d.]+)\s+sol_worst_rel=([\d.eE+-]+) margin=([\d.eE+-]+) "
    r"bad_sol=(\d+)\s+res_worst_rel=([\d.eE+-]+) margin=([\d.eE+-]+) bad_res=(\d+)\s+=> (PASS|FAIL)"
)
MARKERS = ("ReportTensorSizeOverflow", "SIGABRT", "AddressSanitizer",
           "runtime error", "out of bounds", "Segmentation")

cases = []
for label, boundary, argv in CASES:
    log = (EV / f"case-{label}.log").read_text(encoding="utf-8", errors="replace")
    cfg = next((l for l in log.splitlines() if l.startswith("[cfg]")), None)
    attempts = [
        {"n": int(m.group(1)), "wall_ms": float(m.group(2)),
         "sol_worst_rel": float(m.group(3)), "bad_sol": int(m.group(5)),
         "res_worst_rel": float(m.group(6)), "bad_res": int(m.group(8)),
         "verdict": m.group(9)}
        for m in RES_RE.finditer(log)
    ]
    summary = next((l for l in log.splitlines() if l.startswith("[summary]")), None)
    rc_m = re.search(r"### exit_code=(\d+)", log)
    rc = int(rc_m.group(1)) if rc_m else None
    marker_counts = {k: log.count(k) for k in MARKERS}
    # 首个失败元素：solution 张量 batch0/offset0
    got = want = lim = None
    g = re.search(r"\[sol dbg\] got\[0\.\.3\] = ([-\d.eE ]+)", log)
    w = re.search(r"\[sol dbg\] want\[0\.\.3\] = ([-\d.eE ]+)", log)
    if g and w:
        got = float(g.group(1).split()[0])
        want = float(w.group(1).split()[0])
        lim = 1e-4 + 1e-4 * abs(want)
    cases.append({
        "label": label,
        "boundary": boundary,
        "argv": argv,
        "cfg_line": cfg,
        "exit_code": rc,
        "attempts": attempts,
        "summary_line": summary,
        "deterministic": len(attempts) > 1 and len({(a["sol_worst_rel"], a["bad_sol"], a["res_worst_rel"]) for a in attempts}) == 1,
        "first_failing_element": (
            {"tensor": "solution", "batch": 0, "offset": 0,
             "got": got, "want": want,
             "abs_err": abs(want - got) if (got is not None and want is not None) else None,
             "limit": lim,
             "evidence_line": "[sol dbg] got[0..3] / want[0..3]（见 case-%s.log）" % label}
            if attempts and attempts[0]["verdict"] == "FAIL" else None),
        "runtime_boundary_markers": {k: v for k, v in marker_counts.items() if v},
    })

n_pass = sum(1 for c in cases if c["attempts"] and c["attempts"][0]["verdict"] == "PASS")
n_fail = len(cases) - n_pass
out = {
    "instance": "L-20",
    "hypothesis": "n=1/k=1/m=n/batch=3 四边界在仿真全 PASS 且无越界",
    "rerun_at": "2026-10-18T11:45+08:00（本轮实跑；沙箱 /tmp/vm3-L-20/lstsq，kernel 与源树 diff=SAME）",
    "verdict": "PASS" if n_pass == len(cases) else "FAIL",
    "harness": {
        "entry": "local/cpu_sim/build_and_run_lstsq.sh（tikicpulib 功能仿真，g++ -O0）",
        "tolerance": "ATOL=1e-4 RTOL=1e-4（cpu_sim_main.cpp:35-36）",
        "retries_default": 4,
        "asan_linked": False,
        "asan_note": "g++ 无 -fsanitize=address ⇒『无 ASAN 报错』恒真，不作证据；越界判据用 tikicpulib 运行时 ReportTensorSizeOverflow + SIGABRT",
    },
    "counts": {"cases_run": len(cases), "pass": n_pass, "fail": n_fail,
               "cases_with_runtime_boundary_error": sum(1 for c in cases if c["runtime_boundary_markers"])},
    "cases": cases,
}
(EV / "cases-summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out["counts"], ensure_ascii=False))
for c in cases:
    print(c["label"], c["cfg_line"], "exit=", c["exit_code"], "->", c["summary_line"],
          "markers=", c["runtime_boundary_markers"], "first_bad=", c["first_failing_element"])
