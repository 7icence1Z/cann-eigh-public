#!/usr/bin/env python3
# [W571y-pingpong] 同步原语计数驱动：对 4 个小形状（n=15/16/50/64）跑在榜 kernel，
# 抓 [EVT] 段（V_S / S_V / GetValue / SetValue / vecOps / vecElems / PipeBarrier）。
# 只读 work\ 下的 kernel 副本，唯一写入 ref\research\w571y_pingpong\。
import os
import re
import sys
import json
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SH = HERE / "sh"
sys.path.insert(0, str(SH))
os.environ["EIGH_PHASE_STATS"] = "1"

import run as R  # noqa: E402

CASES = [
    # (label, n, batch, uplo, blocks)
    ("c1_n16_b1",   16, 1, 0, 1),
    ("c7_n16_b1",   16, 1, 1, 1),
    ("c4_n15_b1",   15, 1, 0, 1),
    ("c10_n15_b1",  15, 1, 1, 1),
    ("c5_n50_b3",   50, 3, 0, 3),
    ("c11_n50_b3",  50, 3, 1, 3),
    ("c8_n64_b4",   64, 4, 0, 4),
    ("c2_n64_b4",   64, 4, 1, 4),
]


def parse_evt(txt):
    out = {}
    for m in re.finditer(r"\[EVT\]\s+(\S+)\s+set=\s*(\d+)\s+wait=\s*(\d+)", txt):
        out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    for m in re.finditer(r"\[EVT\]\s+(PIPE_\w+)\s+(\d+)\s*$", txt, re.M):
        out[m.group(1)] = (int(m.group(2)), 0)
    m = re.search(r"\[EVT\]\s+vecOps=(\d+) vecElems=(\d+) ubget=(\d+) ubset=(\d+)", txt)
    if m:
        out["vecOps"], out["vecElems"], out["ubget"], out["ubset"] = [int(x) for x in m.groups()]
    return out


def main():
    variant = Path(sys.argv[1]) if len(sys.argv) > 1 else (HERE / "var_base")
    tag = variant.name
    tmp = Path(tempfile.gettempdir()) / f"pp_{tag}.bin"
    res = {}
    for label, n, batch, uplo, blocks in CASES:
        ok, msg = R.build_and_run(variant, n, batch, uplo, 0, 12345, tmp, blocks=blocks)
        if not ok:
            print(f"{label}: FAIL {msg[:400]}")
            continue
        d = parse_evt(msg)
        d["_n"], d["_batch"], d["_blocks"] = n, batch, blocks
        n2, b2, A, W, V = R.load_out(tmp)
        pr_raw, pr_sign, lam_err, orth, recon, fin, worst = R.score(A, W, V, n2, b2)
        d["pr_raw"], d["pr_sign"], d["lam_err"] = pr_raw, pr_sign, lam_err
        res[label] = d
        vs = d.get("V_S", (0, 0))
        sv = d.get("S_V", (0, 0))
        print(f"{label:12s} n={n:3d} b={batch} blocks={blocks} | "
              f"V_S set/wait={vs[0]:4d}/{vs[1]:4d}  S_V set/wait={sv[0]:4d}/{sv[1]:4d}  "
              f"PipeBarrierV={d.get('PIPE_V', (0,0))[0]:4d} | "
              f"vecOps={d.get('vecOps'):6d} vecElems={d.get('vecElems'):8d} "
              f"ubget={d.get('ubget'):5d} ubset={d.get('ubset'):5d} | "
              f"pr_raw={pr_raw:.4f} lam_err={lam_err:.2e}")
    outjson = HERE / f"evt_{tag}.json"
    outjson.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {outjson}")


if __name__ == "__main__":
    main()
