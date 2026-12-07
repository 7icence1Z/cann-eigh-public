#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W491 多核一致性对拍：同一变体在 blocks=1 与 blocks=N 下的输出必须**逐位相同**。

    py -3 tools\\hostsim\\suite_dual.py --variant D:\\cann2026\\cann-eigh-w27\\eigh\\variants\\w486-s3
    py -3 tools\\hostsim\\suite_dual.py --variant <v> --blocks 1,2,4 --cases 2,8
    py -3 tools\\hostsim\\suite_dual.py --variant <v> --blocks-big 1,4 --big-n 129

为什么必须逐位而不是 isclose：
  * 现在主干是 `parOk = false` + `batchStride = blkNum`，多核只沿 batch 切。
    batch=1 的 case 在 blocks>1 时**只有 blk0 干活**，其余核必须完全无副作用；
    逐位相同是「空转核没有踩到别人的 UB/GM」的唯一严格判据（isclose 会把脏写吞掉）。
  * batch<blocks 时多出来的核同样必须空转；batch>blocks 时切分必须仍然完备。
  * 将来真做矩阵内并行（SyncAll 版本）时，这个脚本直接变成**验收尺**：
    改完之后 12/12 仍须与单核逐位相同 —— 只要并行方式是"按列切 + 每列符号规范化
    仍在列内完成"，逐位就是可期望的；做不到逐位就必须在这里显式降级为容差判据。

同时报 `[HOSTSIM] mc sync:` 行（每核 SyncAll/CrossCore 计数）：
  * 各核屏障次数不一致 = 真机死锁（替身里也会挂/超时）；
  * CrossCoreSet/Wait 不配对 = 真机挂起。

判据：
  PASS  = 输出与单核逐位相同 且 题面判据（有限/λ/正交/重构）全过
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402


RE_SYNC = re.compile(r"\[HOSTSIM\] mc sync: blocks=(\d+) syncall=(\d+) barrier3=(\d+) "
                     r"crossSet=(\d+) crossWait=(\d+)(.*)")
RE_UB = re.compile(r"UB 累计占用 = (\d+) B")


def parse_sync(msg: str):
    m = RE_SYNC.search(msg or "")
    if not m:
        return None
    return dict(blocks=int(m.group(1)), syncall=int(m.group(2)), barrier3=int(m.group(3)),
                cross_set=int(m.group(4)), cross_wait=int(m.group(5)),
                note=m.group(6).strip())


def parse_ub(msg: str):
    m = RE_UB.search(msg or "")
    return int(m.group(1)) if m else -1


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a).view(np.uint32)


def run_one(vdir: Path, n: int, batch: int, uplo: int, blocks: int, out: Path,
            mode: int, seed: int):
    ok, msg = R.build_and_run(vdir, n, batch, uplo, mode, seed, out, blocks=blocks)
    if not ok:
        return None, msg
    n2, b2, A, W, V = R.load_out(out)
    sc = R.score(A, W, V, n2, b2)
    return dict(A=A, W=W, V=V, score=sc, ub=parse_ub(msg), sync=parse_sync(msg)), msg


def crit(sc):
    pr_raw, pr_sign, lam_err, orth, recon, fin, worst = sc
    why = []
    if not fin:
        why.append("非有限")
    if not (lam_err <= 1e-4):
        why.append("λ")
    if not (orth <= 1e-4):
        why.append("正交")
    if not (recon <= 1e-4):
        why.append("重构")
    return (not why), why, pr_raw, lam_err, orth, recon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--blocks", default="1,2,4,8,40",
                    help="n < big-n 的 case 用这组核数（默认 1,2,4,8,40）")
    ap.add_argument("--blocks-big", default="1,4,40",
                    help="n >= big-n 的 case 用这组（默认 1,4,40）")
    ap.add_argument("--big-n", type=int, default=129)
    ap.add_argument("--cases", default="", help="只跑这些 case 号，逗号分隔")
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-blocks", type=int, default=40)
    args = ap.parse_args()

    bl_small = [int(x) for x in args.blocks.split(",") if x.strip()]
    bl_big = [int(x) for x in args.blocks_big.split(",") if x.strip()]
    want = {int(x) for x in args.cases.split(",") if x.strip()}

    tmpdir = Path(tempfile.gettempdir()) / "hostsim_dual"
    tmpdir.mkdir(exist_ok=True)

    grand_bad = 0
    for vspec in args.variant:
        vdir = Path(vspec)
        print(f"\n{'='*118}\n变体: {vdir.name}   ({vdir})\n{'='*118}")
        hdr = (f"{'tc':>3} {'n':>4} {'bt':>3} {'uplo':>4} | {'blk':>4} {'逐位':>5} "
               f"{'题面':>5} {'pr_raw':>7} {'lam':>9} {'orth':>9} {'recon':>9} "
               f"{'UB':>8} | 屏障/每核 CrossCore")
        print(hdr)
        print("-" * len(hdr))
        bad = 0
        for tc, n, batch, uplo in R.CASES:
            if want and tc not in want:
                continue
            blks = [b for b in (bl_small if n < args.big_n else bl_big) if b <= args.max_blocks]
            if 1 not in blks:
                blks = [1] + blks
            ref, msg = run_one(vdir, n, batch, uplo, 1, tmpdir / f"{vdir.name}_tc{tc}_b1.bin",
                               args.mode, args.seed)
            if ref is None:
                print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {'1':>4} {'--':>5} {'--':>5} "
                      f"单核运行失败")
                print("    " + (msg or "").replace("\n", "\n    ")[:1500])
                bad += 1
                continue
            ok_ref, why_ref, pr_raw, lam, orth, recon = crit(ref["score"])
            if not ok_ref:
                print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {'1':>4} {'ref':>5} {'FAIL':>5} "
                      f"{pr_raw:>7.4f} {lam:>9.2e} {orth:>9.2e} {recon:>9.2e} "
                      f"{ref['ub']:>8} | 单核自身不过题面判据[{','.join(why_ref)}]")
                bad += 1
                continue
            sy = ref["sync"]
            sy_txt = "-" if sy is None else (f"{sy['syncall']}/{sy['barrier3']}"
                                            f" s{sy['cross_set']}w{sy['cross_wait']}")
            print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {1:>4} {'ref':>5} {'PASS':>5} "
                  f"{pr_raw:>7.4f} {lam:>9.2e} {orth:>9.2e} {recon:>9.2e} "
                  f"{ref['ub']:>8} | {sy_txt}")

            for blk in blks:
                if blk == 1:
                    continue
                got, msg = run_one(vdir, n, batch, uplo, blk,
                                   tmpdir / f"{vdir.name}_tc{tc}_b{blk}.bin",
                                   args.mode, args.seed)
                if got is None:
                    print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {blk:>4} {'--':>5} {'--':>5} "
                          f"运行失败")
                    print("    " + (msg or "").replace("\n", "\n    ")[:1500])
                    bad += 1
                    continue
                sameW = np.array_equal(bits(got["W"]), bits(ref["W"]))
                sameV = np.array_equal(bits(got["V"]), bits(ref["V"]))
                ok_n, why_n, pr_raw_n, lam_n, orth_n, recon_n = crit(got["score"])
                sy = got["sync"]
                sy_txt = "-" if sy is None else (f"{sy['syncall']}/{sy['barrier3']}"
                                                f" s{sy['cross_set']}w{sy['cross_wait']}")
                if sy and sy["note"]:
                    sy_txt += " " + sy["note"]
                same = sameW and sameV
                good = same and ok_n
                bad += int(not good)
                tag = ("W" if not sameW else "") + ("V" if not sameV else "")
                print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {blk:>4} "
                      f"{'yes' if same else 'NO('+tag+')':>5} "
                      f"{'PASS' if ok_n else 'FAIL':>5} "
                      f"{pr_raw_n:>7.4f} {lam_n:>9.2e} {orth_n:>9.2e} {recon_n:>9.2e} "
                      f"{got['ub']:>8} | {sy_txt}"
                      + ("" if good else f"   <-- {','.join(why_n) or '逐位不一致'}"))
        print("-" * len(hdr))
        if bad:
            print(f"变体 {vdir.name}: {bad} 条不一致/失败 —— 多核口径不安全")
        else:
            print(f"变体 {vdir.name}: 全部 case 在所有核数下与单核逐位相同，题面判据全过")
        grand_bad += bad
    return 1 if grand_bad else 0


if __name__ == "__main__":
    sys.exit(main())
