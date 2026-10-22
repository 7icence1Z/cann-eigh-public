#!/usr/bin/env python3
"""gen_dump_main.py — 从 lstsq 的 cpu_sim_main.cpp 生成「带位模式 dump」的副本。

只读项目树，产物写 /tmp。在 [result] 打印之后、`if (ok) return` 之前插入一段
fwrite：把 solution（batch*n*k）与 residuals（batch*k+8）的原始 float 字节写到
$VM3_DUMP，用于两份 kernel 的逐位比对（J2）。

用法: python3 gen_dump_main.py <out.cpp>
"""
import pathlib
import sys

SRC = pathlib.Path('/home/wzh/go/cannjudge/lstsq/local/cpu_sim/cpu_sim_main.cpp')
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '/tmp/vm3-VP-402-iter/dump_main.cpp')

ANCHOR = '        if (ok) { std::printf("[summary] PASS\\n"); return 0; }'

DUMP = '''        // ===== W22-VP-402: sol/res 位模式 dump（逐位比对用）=====
        {
            const char* dp = getenv("VM3_DUMP");
            if (dp && dp[0]) {
                FILE* f = std::fopen(dp, "wb");
                if (f) {
                    const size_t solBytes = (size_t)a.batch * sPer * sizeof(float);
                    const size_t resBytes = (size_t)(a.batch * rPer + 8) * sizeof(float);
                    std::fwrite(sGM, 1, solBytes, f);
                    std::fwrite(rGM, 1, resBytes, f);
                    std::fclose(f);
                    std::printf("[dump] %s sol=%zu res=%zu bytes\\n", dp, solBytes, resBytes);
                }
            }
        }
'''


def main() -> int:
    text = SRC.read_text(encoding='utf-8')
    n = text.count(ANCHOR)
    if n != 1:
        print(f'[gen_dump_main] anchor 命中 {n} 次（预期 1），harness 可能已变，拒绝生成', file=sys.stderr)
        return 2
    text = text.replace(ANCHOR, DUMP + ANCHOR)
    if '#include <cstdlib>' not in text:
        text = text.replace('#include <cstdio>', '#include <cstdio>\n#include <cstdlib>', 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding='utf-8')
    print(OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
