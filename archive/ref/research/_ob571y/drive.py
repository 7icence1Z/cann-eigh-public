# -*- coding: utf-8 -*-
"""本地 hostsim 差分驱动：只写 ref\research\_ob571y\ 下，不碰 work\。
目的：拿 `est`（已被 16.12ns/条 + 6.0us 校准到榜面的指令代理）在 blocks=1 vs blocks=20 上的差，
      量出「19 个空转核实际付了多少账」以及 n=15 vs n=16 的差。
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shim"))
import run as R  # noqa: E402

VAR = HERE / "var"
TMP = HERE / "out"
TMP.mkdir(exist_ok=True)


def go(n, batch, uplo, blocks):
    out = TMP / f"o_{n}_{batch}_{uplo}_{blocks}.bin"
    ok, msg = R.build_and_run(VAR, n, batch, uplo, 0, 12345, out, blocks=blocks)
    if not ok:
        return {"n": n, "blocks": blocks, "err": msg[:800]}
    exe = str(R.LAST_EXE)
    env = dict(os.environ, EIGH_PHASE_STATS="1")
    r = subprocess.run([exe, str(n), str(batch), str(uplo), "0", "12345",
                        str(out), str(blocks)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    txt = r.stderr or ""
    res = {"n": n, "batch": batch, "uplo": uplo, "blocks": blocks, "err": None}
    m = re.search(r"TOTAL\s+(\d+)\s+(\d+)\s+(\d+)", txt)
    if m:
        res["est"] = int(m.group(3))
        res["vecOps"] = int(m.group(1))
        res["vecElems"] = int(m.group(2))
    else:
        res["raw"] = txt[-1500:]
    for f in ("ubget", "ubset", "gmget", "gmset"):
        mm = re.search(r"TOTAL.*?$", txt, re.M)
    # 逐字段从 phase 0 行取（phase 永远 0，见 W571y_PHASE_STATS_PROBE.md:352）
    m0 = re.search(r"\[PHASE\] 0 copy\+triangle\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", txt)
    if m0:
        res["ubget"] = int(m0.group(4))
        res["ubset"] = int(m0.group(5))
        res["gmget"] = int(m0.group(6))
        res["gmset"] = int(m0.group(7))
    ms = re.search(r"mc sync: blocks=(\d+) syncall=(\d+) barrier3=(\d+) crossSet=(\d+) crossWait=(\d+)", txt)
    if ms:
        res["syncall"] = int(ms.group(2))
    return res


if __name__ == "__main__":
    rows = []
    for n in (15, 16):
        for blocks in (1, 4, 20):
            rows.append(go(n, 1, 0, blocks))
    # n=50 (batch=3) / n=64 (batch=4)：看 20 核时有多少核真干活
    for n, b in ((50, 3), (64, 4)):
        for blocks in (1, b, 20):
            rows.append(go(n, b, 0, blocks))
    for r in rows:
        print(r)
    (HERE / "ob_raw.json").write_text(repr(rows), encoding="utf-8")
