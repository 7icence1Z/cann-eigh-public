# -*- coding: utf-8 -*-
"""per-segment 账单（ops / elems / ubget / ubset / setF / wtF）。只写 ref/research/w571y_n50n64/。"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shim"))
import run as R  # noqa: E402

VAR = HERE / "var" / "seg"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

RE_PH = re.compile(r"\[PHASE\] (\S+(?: \S+)?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%")
RE_SY = re.compile(r"\[SYNC\] (\S+(?: \S+)?)\s+(\d+)\s+(\d+)")


def go(n, batch, mode=0, uplo=0, blocks=20, seed=12345, tag=""):
    f = OUT / f"s_{n}_{batch}_{mode}_{uplo}_{blocks}{tag}.bin"
    ok, msg = R.build_and_run(VAR, n, batch, uplo, mode, seed, f, blocks=blocks)
    if not ok:
        return None, msg
    env = dict(os.environ, EIGH_PHASE_STATS="1")
    r = subprocess.run([str(R.LAST_EXE), str(n), str(batch), str(uplo), str(mode),
                        str(seed), str(f), str(blocks)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    ph, sy = {}, {}
    for ln in (r.stderr or "").split("\n"):
        m = RE_PH.match(ln.strip())
        if m and m.group(1) != "phase":
            ph[m.group(1)] = dict(ops=int(m.group(2)), elems=int(m.group(3)),
                                  est=int(m.group(4)), get=int(m.group(5)),
                                  set=int(m.group(6)))
        m = RE_SY.match(ln.strip())
        if m and m.group(1) != "phase":
            sy[m.group(1)] = dict(setF=int(m.group(2)), wtF=int(m.group(3)))
    for k in ph:
        ph[k].update(sy.get(k, dict(setF=0, wtF=0)))
    return dict(n=n, batch=batch, mode=mode, uplo=uplo, blocks=blocks,
                phase=ph, total=sy.get("TOTAL"), rc=r.returncode), None


def show(d):
    print(f"### n={d['n']} batch={d['batch']} mode={d['mode']} uplo={d['uplo']} blk={d['blocks']}")
    print(f"  {'seg':<14}{'ops':>8}{'elems':>10}{'get':>6}{'set':>6}{'setF':>6}{'wtF':>6}")
    tp = te = tg = ts = tf = 0
    for k, v in d["phase"].items():
        print(f"  {k:<14}{v['ops']:>8}{v['elems']:>10}{v['get']:>6}{v['set']:>6}"
              f"{v['setF']:>6}{v['wtF']:>6}")
        tp += v["ops"]; te += v["elems"]; tg += v["get"]; ts += v["set"]; tf += v["setF"]
    print(f"  {'SUM(16 seg)':<14}{tp:>8}{te:>10}{tg:>6}{ts:>6}{tf:>6}")
    print(f"  TOTAL {d['total']}")


if __name__ == "__main__":
    res = []
    for n, b in ((64, 4), (50, 3), (16, 1), (15, 1)):
        d, err = go(n, b)
        if err:
            print("ERR", n, err[:600])
            continue
        res.append(d)
        show(d)
    (HERE / "seg_raw.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    print("saved seg_raw.json")
