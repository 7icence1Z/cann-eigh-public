# -*- coding: utf-8 -*-
"""回滚 addcnt.py / addcnt2.py 对各字段的占用（字段 6..10 是仿真器原有的直方图）。
只保留合法计数：0=ubget 1=ubset 2=gmget 3=gmset 4=elems 5=ops 11=setF 12=wtF。"""
from pathlib import Path

P = Path(__file__).resolve().parent / "shim" / "kernel_operator.h"
s = P.read_text(encoding="utf-8", errors="replace")

for code in (" HsAdd(6, 1);", " HsAdd(7, 1);", " HsAdd(8, 1);", " HsAdd(9, 1);"):
    s = s.replace(code, "")

new = """template <HardEvent e>
static inline void SetFlag(event_t) {
    if (HsStatsOn()) {
        HsThreadCtx& c = HsCtx();
        c.cnt[c.phase][11] += 1;
        if constexpr (e == HardEvent::V_S)         c.cnt[c.phase][10] += 1;
        else if constexpr (e == HardEvent::S_V)    c.cnt[c.phase][13] += 1;
        else if constexpr (e == HardEvent::MTE2_S) c.cnt[c.phase][14] += 1;
        else if constexpr (e == HardEvent::S_MTE3) c.cnt[c.phase][15] += 1;
    } }"""
old = """template <HardEvent e>
static inline void SetFlag(event_t) {
    if (HsStatsOn()) { HsThreadCtx& c = HsCtx(); c.cnt[c.phase][11] += 1; } }"""
assert s.count(new) == 1
s = s.replace(new, old)
P.write_text(s, encoding="utf-8", newline="\n")
print("reverted")
