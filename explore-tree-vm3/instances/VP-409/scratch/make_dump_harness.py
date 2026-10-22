"""VP-409 J2 helper: 生成带 sol 逐位 dump 的 cpu_sim harness 副本 + 专用 build 脚本。

只写 instances/VP-409/scratch 与 /tmp；不改 lstsq 项目树。
"""
import re
from pathlib import Path

SIM = Path('/home/wzh/go/cannjudge/lstsq/local/cpu_sim')
SCRATCH = Path('/home/wzh/go/verimode3/instances/VP-409/scratch')
OUT = Path('/tmp/vm3-VP-409-dump')

src = (SIM / 'cpu_sim_main.cpp').read_text(encoding='utf-8')

ANCHOR = "        std::memcpy(Rf.data(), rGM, Rf.size() * sizeof(float));\n"
assert src.count(ANCHOR) == 1, src.count(ANCHOR)

DUMP = ANCHOR + """        // VP-409: 逐位 dump solution（float bit 模式），用于 1 核 / 4 核 比对
        {
            const char *dp = std::getenv("SOL_DUMP");
            if (dp && *dp) {
                FILE *df = std::fopen(dp, "a");
                if (df) {
                    std::fprintf(df, "# attempt=%d cores=%u batch=%u\\n", attempt, cores, a.batch);
                    for (size_t i = 0; i < Xf.size(); ++i) {
                        uint32_t u = 0u;
                        std::memcpy(&u, &Xf[i], sizeof(u));
                        std::fprintf(df, "%08x\\n", u);
                    }
                    std::fclose(df);
                }
            }
        }
"""

patched = src.replace(ANCHOR, DUMP)
(SCRATCH / 'cpu_sim_main_dump.cpp').write_text(patched, encoding='utf-8')

# 基于 build_and_run_lstsq.sh 生成专用构建脚本：main 换成 dump 版，OUT 固定
sh = (SIM / 'build_and_run_lstsq.sh').read_text(encoding='utf-8')
sh = re.sub(r'^HERE=.*$', f'HERE="{SIM}"', sh, flags=re.M)
sh = re.sub(r'^PROJ=.*$', 'PROJ="/home/wzh/go/cannjudge/lstsq"', sh, flags=re.M)
sh = re.sub(r'^OUT=.*$', f'OUT="{OUT}"', sh, flags=re.M)
assert sh.count('"$HERE/cpu_sim_main.cpp"') == 1
sh = sh.replace('"$HERE/cpu_sim_main.cpp"', f'"{SCRATCH / "cpu_sim_main_dump.cpp"}"')
# KERNEL_SRC / KERNEL_DIR 由环境变量注入（见 gen 脚本调用方）
sh = re.sub(r'^KERNEL_SRC=.*$', 'KERNEL_SRC="${VP409_KERNEL_SRC:?}"', sh, flags=re.M)
sh = re.sub(r'^KERNEL_DIR=.*$', 'KERNEL_DIR="${VP409_KERNEL_DIR:?}"', sh, flags=re.M)
(SCRATCH / 'build_dump.sh').write_text(sh, encoding='utf-8')
print('wrote', SCRATCH / 'cpu_sim_main_dump.cpp')
print('wrote', SCRATCH / 'build_dump.sh')
