#!/usr/bin/env python3
# 在 /tmp 生成 harness 副本：加 (a) 每元素最坏相对误差位置 (b) 全 solution 的 hex 位打印
import io, sys

src = "/home/wzh/go/cannjudge/lstsq/local/cpu_sim/cpu_sim_main.cpp"
dst = "/tmp/vm3-VP-204-bits/main_bits.cpp"
s = io.open(src, encoding="utf-8").read()

anchor_bits = '        if (ok) { std::printf("[summary] PASS\\n"); return 0; }'
assert s.count(anchor_bits) == 1, s.count(anchor_bits)
bits = (
    '        { std::printf("[bits]");\n'
    '          for (size_t q = 0; q < Xf.size(); ++q) { uint32_t u; std::memcpy(&u, &Xf[q], 4); std::printf(" %08x", u); }\n'
    '          std::printf("\\n"); }\n'
    '        { double wr = 0.0; size_t wi = 0;\n'
    '          for (size_t q = 0; q < Xf.size(); ++q) {\n'
    '            const double got = (double)Xf[q], want = Xgold[q];\n'
    '            const double err = std::fabs(got - want);\n'
    '            const double rel = (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;\n'
    '            if (rel > wr) { wr = rel; wi = q; }\n'
    '          }\n'
    '          std::printf("[errpos] worst_idx=%zu row=%zu col=%zu rel=%.6e  (n=%u k=%u)\\n",\n'
    '                      wi, wi / (size_t)a.k, wi % (size_t)a.k, wr, a.n, a.k); }\n'
) + anchor_bits
s = s.replace(anchor_bits, bits)

io.open(dst, "w", encoding="utf-8").write(s)
print("wrote", dst, len(s), "bytes")
