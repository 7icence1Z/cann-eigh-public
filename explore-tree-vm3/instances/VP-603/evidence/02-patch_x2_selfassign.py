#!/usr/bin/env python3
# VP-603 X2: 在 V712 的「原置 0 位置」（V707:383 同一逻辑位置）插入
#   PipeBarrier<PIPE_ALL>(); volatile float tSelf = ubSol.GetValue(nk-1);
#   ubSol.SetValue(nk-1, tSelf); PipeBarrier<PIPE_ALL>();
# 只改 op_kernel/linalg_lstsq.cpp 一个文件；锚点必须唯一。
import sys, pathlib

p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                 "/home/wzh/go/cannjudge/lstsq/work/W33-V603-x2-selfassign/code/op_kernel/linalg_lstsq.cpp")
s = p.read_text(encoding="utf-8")

old = """        // [W29-V708] tau 形式 + 不置 0：直接读「LAPACK dlarfg 舍入是否让 nk-1 匹配 golden」。
        (void)b;
        // 一次性写 solution（行主序 [n][k]，连续 n*k floats）"""

new = """        // [W29-V708] tau 形式 + 不置 0：直接读「LAPACK dlarfg 舍入是否让 nk-1 匹配 golden」。
        (void)b;
        // [W33-V603] X2 判别：取 V707:383「单点置 0」的同一逻辑位置（回代写 ubSol 之后、
        //   写回 GM 之前），把 SetValue(nk-1, 0) 换成「读-回写自身」并前后各加一条
        //   PipeBarrier<PIPE_ALL>。数值完全不变（写回值 == 原值），只改变指令流与同步点；
        //   若平台上 c1 因此恢复非 0，则 V707 置 0 的收益来自时序/DCE 而非数值。
        AscendC::PipeBarrier<PIPE_ALL>();
        volatile float tSelf = ubSol.GetValue(mN * mK - 1u);
        ubSol.SetValue(mN * mK - 1u, tSelf);
        AscendC::PipeBarrier<PIPE_ALL>();
        // 一次性写 solution（行主序 [n][k]，连续 n*k floats）"""

assert s.count(old) == 1, f"anchor count={s.count(old)} (expect 1)"
p.write_text(s.replace(old, new), encoding="utf-8")
print("[patch] ok ->", p)
