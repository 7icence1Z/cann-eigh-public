# -*- coding: utf-8 -*-
"""per-segment 账单驱动：var\\seg（带 SEGP 标记的 pkgB1 副本）在各 (n,batch,blocks) 上的
[PHASE] 表。只写 ref\\research\\w571y_n50n64\\ 下。"""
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

ROW = re.compile(r"\[PHASE\] (\S+ ?\S*)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%")


def run_once(n, batch, uplo=0, mode=0, seed=12345, blocks=20):
    f = OUT / f"o_{n}_{batch}_{uplo}_{mode}_{blocks}.bin"
    ok, msg = R.build_and_run(VAR, n, batch, uplo, mode, seed, f, blocks=blocks)
    if not ok:
        return None, msg
    env = dict(os.environ, EIGH_PHASE_STATS="1")
    r = subprocess.run([str(R.LAST_EXE), str(n), str(batch), str(uplo), str(mode),
                        str(seed), str(f), str(blocks)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    txt = r.stderr or ""
    rows = {}
    for ln in txt.split("\n"):
        if not ln.startswith("[PHASE]"):
            continue
        mm = ROW.match(ln.strip())
        if not mm:
            continue
        name = mm.group(1)
        if name == "phase":
            continue
        rows[name] = dict(vecOps=int(mm.group(2)), vecElems=int(mm.group(3)),
                          est=int(mm.group(4)), ubget=int(mm.group(5)),
                          ubset=int(mm.group(6)), gmget=int(mm.group(7)),
                          gmset=int(mm.group(8)), pct=float(mm.group(9)))
    return {"n": n, "batch": batch, "blocks": blocks, "mode": mode, "phase": rows,
            "tail": txt[-400:] if not rows else ""}, None


if __name__ == "__main__":
    todo = [(50, 3, 20), (50, 3, 1), (64, 4, 20), (64, 4, 1),
            (16, 1, 20), (15, 1, 20)]
    res = []
    for n, b, blk in todo:
        d, err = run_once(n, b, blocks=blk)
        print("=" * 100)
        if err:
            print(f"n={n} batch={b} blocks={blk}  ERR {err[:600]}")
            continue
        print(f"n={n} batch={b} blocks={blk}")
        for k, v in d["phase"].items():
            print(f"  {k:<15} ops={v['vecOps']:>8} elems={v['vecElems']:>10} "
                  f"est={v['est']:>9} ubget={v['ubget']:>6} ubset={v['ubset']:>6} "
                  f"gm={v['gmget']}/{v['gmset']} {v['pct']:5.2f}%")
        res.append(d)
    (HERE / "seg_raw.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    print("saved seg_raw.json")
