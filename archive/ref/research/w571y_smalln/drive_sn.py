# -*- coding: utf-8 -*-
"""W571y SMALLN 取证：n=15 / n=16 的 16 段计数器账单。
只读 work\ ；只写 D:\cann2026\ref\research\w571y_smalln\ 。
运行： py -3 drive_sn.py
"""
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
RE_UB = re.compile(r"\[HOSTSIM\] UB 累计占用 = (\d+) B / (\d+) B")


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
    ph, sy, ub = {}, {}, (0, 0)
    for ln in (r.stderr or "").split("\n"):
        s = ln.strip()
        m = RE_PH.match(s)
        if m and m.group(1) != "phase":
            ph[m.group(1)] = dict(ops=int(m.group(2)), elems=int(m.group(3)),
                                  est=int(m.group(4)), get=int(m.group(5)),
                                  set=int(m.group(6)), gmget=int(m.group(7)),
                                  gmset=int(m.group(8)))
        m = RE_SY.match(s)
        if m and m.group(1) != "phase":
            sy[m.group(1)] = dict(setF=int(m.group(2)), wtF=int(m.group(3)))
        m = RE_UB.search(s)
        if m:
            ub = (int(m.group(1)), int(m.group(2)))
    for k in ph:
        ph[k].update(sy.get(k, dict(setF=0, wtF=0)))
    return dict(n=n, batch=batch, mode=mode, uplo=uplo, blocks=blocks, seed=seed,
                phase=ph, total=sy.get("TOTAL"), ub=ub, rc=r.returncode,
                raw=(r.stderr or "")[-4000:]), None


def show(d):
    tot = d["total"] or {}
    print(f"### n={d['n']} batch={d['batch']} mode={d['mode']} uplo={d['uplo']} blk={d['blocks']} seed={d['seed']}")
    print(f"  {'seg':<14}{'ops':>7}{'elems':>9}{'get':>6}{'set':>6}{'gmget':>7}{'gmset':>7}{'setF':>6}{'wtF':>6}")
    tp = te = tg = ts = tf = 0
    for k, v in d["phase"].items():
        print(f"  {k:<14}{v['ops']:>7}{v['elems']:>9}{v['get']:>6}{v['set']:>6}"
              f"{v['gmget']:>7}{v['gmset']:>7}{v['setF']:>6}{v['wtF']:>6}")
        tp += v["ops"]; te += v["elems"]; tg += v["get"]; ts += v["set"]; tf += v["setF"]
    print(f"  {'SUM(16seg)':<14}{tp:>7}{te:>9}{tg:>6}{ts:>6}{'':>7}{'':>7}{tf:>6}")
    print(f"  TOTAL setF/wtF = {tot},  plug(fold by half) = {d['glue']:.2f}  UB={d['ub']}")


if __name__ == "__main__":
    cases = [(16, 1, 20, 12345, ""), (15, 1, 20, 12345, ""),
             (16, 1, 1, 12345, "_b1"), (15, 1, 1, 12345, "_b1"),
             (16, 1, 20, 777, "_s777"), (15, 1, 20, 777, "_s777"),
             (16, 1, 20, 12345, "_u1") if False else (16, 1, 20, 12345, "")]
    res = []
    seen = set()
    for (n, b, blk, seed, tag) in cases:
        key = (n, b, blk, seed, tag)
        if key in seen:
            continue
        seen.add(key)
        d, err = go(n, b, blocks=blk, seed=seed, tag=tag)
        if err:
            print("ERR", n, blk, seed, (err or "")[:800])
            continue
        tp = sum(v["ops"] for v in d["phase"].values())
        tf = sum(v["setF"] for v in d["phase"].values())
        d["glue"] = tp + tf
        res.append({k: v for k, v in d.items()})
        show(d)
    (HERE / "seg_sn.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    print("saved seg_sn.json")
