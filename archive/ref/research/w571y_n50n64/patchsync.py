# -*- coding: utf-8 -*-
"""在 shim 副本里加「流水排空次数」计数器：
   field 11 = SetFlag 次数, field 12 = WaitFlag 次数
并把 host_main 的 [PHASE] 表加两列。只改 ref\\research\\w571y_n50n64\\shim\\。
"""
from pathlib import Path

H = Path(__file__).resolve().parent / "shim"

# ---------- kernel_operator.h ----------
p = H / "kernel_operator.h"
s = p.read_text(encoding="utf-8")

# 1) 计数器加宽
old = "    long long (*cnt)[11];            // 直方计数器 [phase][field]"
assert s.count(old) == 1
s = s.replace(old, "    long long (*cnt)[16];            // 直方计数器 [phase][field]")
old = "        c->cnt = new long long[128][11]();           // 值初始化 ⇒ 全 0"
assert s.count(old) == 1
s = s.replace(old, "        c->cnt = new long long[128][16]();           // 值初始化 ⇒ 全 0")

# 2) SetFlag / WaitFlag 计数
old = "static inline void SetFlag(event_t) {}"
assert s.count(old) == 1, s.count(old)
s = s.replace(old,
              "static inline void SetFlag(event_t) {\n"
              "        if (HsStatsOn()) { HsThreadCtx& c = HsCtx(); c.cnt[c.phase][11] += 1; } }")
old = "static inline void WaitFlag(event_t) {}"
assert s.count(old) == 1, s.count(old)
s = s.replace(old,
              "static inline void WaitFlag(event_t) {\n"
              "        if (HsStatsOn()) { HsThreadCtx& c = HsCtx(); c.cnt[c.phase][12] += 1; } }")
p.write_text(s, encoding="utf-8")
print("kernel_operator.h: cnt widened + SetFlag/WaitFlag counted")

# ---------- host_main.cpp ----------
p = H / "host_main.cpp"
s = p.read_text(encoding="utf-8")
old = ('        std::fprintf(stderr, "[PHASE] %-15s %9s %11s %10s %8s %8s %8s %8s %8s\\n",\n'
       '                     "phase", "vecOps", "vecElems", "est", "ubget", "ubset", "gmget", "gmset", "est%");')
assert s.count(old) == 1, s.count(old)
s = s.replace(old,
              '        std::fprintf(stderr, "[PHASE] %-15s %9s %11s %10s %8s %8s %8s %8s %8s %8s %8s\\n",\n'
              '                     "phase", "vecOps", "vecElems", "est", "ubget", "ubset", "gmget", "gmset", "setF", "wtF", "est%");')
old = ('            std::fprintf(stderr, "[PHASE] %-15s %9lld %11lld %10lld %8lld %8lld %8lld %8lld %7.2f%%\\n",\n'
       '                         kName[k], HsCntTotal(k, 5), HsCntTotal(k, 4), estv[k],\n'
       '                         HsCntTotal(k, 0), HsCntTotal(k, 1),\n'
       '                         HsCntTotal(k, 2), HsCntTotal(k, 3),\n'
       '                         tot ? 100.0 * (double)estv[k] / (double)tot : 0.0);')
assert s.count(old) == 1, s.count(old)
s = s.replace(old,
              '            std::fprintf(stderr, "[PHASE] %-15s %9lld %11lld %10lld %8lld %8lld %8lld %8lld %8lld %8lld %7.2f%%\\n",\n'
              '                         kName[k], HsCntTotal(k, 5), HsCntTotal(k, 4), estv[k],\n'
              '                         HsCntTotal(k, 0), HsCntTotal(k, 1),\n'
              '                         HsCntTotal(k, 2), HsCntTotal(k, 3),\n'
              '                         HsCntTotal(k, 11), HsCntTotal(k, 12),\n'
              '                         tot ? 100.0 * (double)estv[k] / (double)tot : 0.0);')
old = ('        std::fprintf(stderr, "[PHASE] %-15s %9s %11s %10lld %8s %8s %8s %8s %7.2f%%\\n",\n'
       '                     "TOTAL", "", "", tot, "", "", "", "", 100.0);')
assert s.count(old) == 1, s.count(old)
s = s.replace(old,
              '        long long tS = 0, tW = 0;\n'
              '        for (int k = 0; k < 16; ++k) { tS += HsCntTotal(k, 11); tW += HsCntTotal(k, 12); }\n'
              '        std::fprintf(stderr, "[PHASE] %-15s %9s %11s %10lld %8s %8s %8s %8s %8lld %8lld %7.2f%%\\n",\n'
              '                     "TOTAL", "", "", tot, "", "", "", "", tS, tW, 100.0);')
p.write_text(s, encoding="utf-8")
print("host_main.cpp: [PHASE] 增加 setF/wtF 两列")
