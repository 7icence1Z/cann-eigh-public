# -*- coding: utf-8 -*-
"""把 SetFlag 按 HardEvent 分桶计数：V_S->10  S_V->13  MTE2_S->14  S_MTE3->15（11 仍为总数）。"""
from pathlib import Path

P = Path(__file__).resolve().parent / "shim" / "kernel_operator.h"
s = P.read_text(encoding="utf-8", errors="replace")

old = """template <HardEvent e>
static inline void SetFlag(event_t) {
    if (HsStatsOn()) { HsThreadCtx& c = HsCtx(); c.cnt[c.phase][11] += 1; } }"""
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
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
P.write_text(s, encoding="utf-8", newline="\n")
print("patched SetFlag buckets")
