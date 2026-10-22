#!/usr/bin/env python3
"""extract_flags.py — 从 lstsq 的 build_and_run_lstsq.sh 抽出编译参数（INC/DEF/LIBDIRS/RP/LIBS）。

只读项目树。输出若干 `export NAME="..."` 行，供 bash eval 使用；变量里保留
$A / $HERE / $KERNEL_DIR 占位，由调用方在 eval 前定义。

用法: eval "$(python3 extract_flags.py)"
"""
import pathlib
import re
import sys

HARNESS = pathlib.Path('/home/wzh/go/cannjudge/lstsq/local/cpu_sim/build_and_run_lstsq.sh')
NAMES = ('INC', 'DEF', 'LIBDIRS', 'RP', 'LIBS')


def main() -> int:
    src = HARNESS.read_text(encoding='utf-8')
    for name in NAMES:
        m = re.search(r'^' + name + r'="(.*?)"\s*\n', src, re.M | re.S)
        if not m:
            print(f'[extract_flags] 未找到 {name}= 定义', file=sys.stderr)
            return 2
        val = m.group(1).replace('"', '\\"')
        print(f'export {name}="{val}"')
    return 0


if __name__ == '__main__':
    sys.exit(main())
