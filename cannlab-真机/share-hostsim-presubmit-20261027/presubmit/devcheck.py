"""devcheck.py — 提交前的已知设备约束静态检查，不调用官方编译器。

背景：w173 用 `static bool g_sfF32` 做运行时开关，hostsim(g++) 正常，
AscendC 设备侧 12/12 Compile Error。此脚本专门拦这一类。

检查项（全部为 AscendC kernel 的已知约束）：
  [1] 文件作用域的可变变量（非 const/constexpr）—— 设备侧不允许
  [2] 函数内的 static 局部变量（可变状态）
  [3] 动态分配 / 标准库容器 / 流式 IO / printf
用法：python devcheck.py <变体目录>
"""
import io
import re
import sys
from pathlib import Path

TYPES = r'(?:bool|int|int32_t|int64_t|uint32_t|uint64_t|unsigned|char|float|double|auto|size_t|long)'
SCOPE_VAR = re.compile(r'^(?:static\s+)?' + TYPES + r'\s+\w+\s*(?:=|;|\[)')
BAD_TOKENS = [
    (r'thread_local', '线程局部存储'),
    (r'std::vector', '标准库容器'),
    (r'std::string', '标准库字符串'),
    (r'std::map', '标准库容器'),
    (r'std::array', '标准库容器'),
    (r'std::cout', '流式 IO'),
    (r'iostream', '流式 IO'),
    (r'\bnew\b', '动态分配'),
    (r'\bdelete\b', '动态分配'),
    (r'\bmalloc\b', '动态分配'),
    (r'\bfree\s*\(', '动态分配'),
    (r'\bprintf\b', 'kernel 内不可用的 IO'),
]


def strip_comments(line, in_block):
    out = []
    i = 0
    while i < len(line):
        if in_block:
            j = line.find('*/', i)
            if j < 0:
                return ''.join(out), True
            i = j + 2
            in_block = False
        else:
            if line.startswith('//', i):
                break
            if line.startswith('/*', i):
                in_block = True
                i += 2
            else:
                out.append(line[i])
                i += 1
    return ''.join(out), in_block


def check(path):
    issues = []
    lines = io.open(path, encoding='utf-8', errors='replace').read().splitlines()
    depth = 0
    in_block = False
    for no, raw in enumerate(lines, 1):
        code, in_block = strip_comments(raw, in_block)
        s = code.strip()
        if not s:
            continue
        at_file_scope = (depth == 0)
        if at_file_scope and SCOPE_VAR.match(s) and not s.startswith(('using', 'typedef')):
            if not re.search(r'\b(const|constexpr)\b', s):
                issues.append((no, 1, '文件作用域可变变量（设备侧不允许）', s[:90]))
        if not at_file_scope and re.search(r'\bstatic\b', s) and \
                SCOPE_VAR.match(re.sub(r'^static\s+', '', s)):
            issues.append((no, 2, '函数内 static 局部变量（可变状态）', s[:90]))
        for tok, why in BAD_TOKENS:
            if re.search(tok, s):
                issues.append((no, 3, '禁用记号 ' + tok + '（' + why + '）', s[:90]))
        depth += code.count('{') - code.count('}')
        if depth < 0:
            depth = 0
    return issues


def main():
    if len(sys.argv) < 2:
        print('用法: python devcheck.py <变体目录>')
        return 2
    d = Path(sys.argv[1])
    src = d / 'linalg_eigh.cpp'
    if not src.exists():
        print('找不到 ' + str(src))
        return 2
    issues = check(src)
    print('[devcheck] ' + d.name + '   ' + src.name + ' (' + str(src.stat().st_size) + ' B)')
    if not issues:
        print('  DEVCHECK-PASS：未发现规则覆盖的禁用构造；未执行官方CANN编译')
        return 0
    for no, kind, msg, snip in issues:
        print('  行 ' + str(no).rjust(5) + '  [' + str(kind) + '] ' + msg)
        print('              ' + snip)
    print('  DEVCHECK-FAIL：' + str(len(issues)) + ' 处')
    return 1


if __name__ == '__main__':
    sys.exit(main())
