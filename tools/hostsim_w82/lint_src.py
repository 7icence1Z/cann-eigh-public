import io, re, sys, os
from pathlib import Path

OPEN = {'(': ')', '[': ']', '{': '}'}
CLOSE = set(OPEN.values())


def strip_code(text):
    """去掉注释与字符串/字符字面量，保留换行以维持行号。"""
    out = []
    i, n = 0, len(text)
    state = None  # None | 'line' | 'block' | 'str' | 'chr'
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ''
        if state is None:
            if c == '/' and nxt == '/':
                state = 'line'; out.append(' '); i += 2; continue
            if c == '/' and nxt == '*':
                state = 'block'; out.append(' '); i += 2; continue
            if c == '"':
                state = 'str'; out.append(' '); i += 1; continue
            if c == "'":
                state = 'chr'; out.append(' '); i += 1; continue
            out.append(c); i += 1; continue
        if state == 'line':
            if c == '\n':
                state = None; out.append('\n')
            else:
                out.append(' ')
            i += 1; continue
        if state == 'block':
            if c == '*' and nxt == '/':
                state = None; out.append('  '); i += 2; continue
            out.append('\n' if c == '\n' else ' '); i += 1; continue
        # str / chr
        if c == '\\':
            out.append('  '); i += 2; continue
        if (state == 'str' and c == '"') or (state == 'chr' and c == "'"):
            state = None
        out.append('\n' if c == '\n' else ' '); i += 1
    return ''.join(out)


def check_file(p):
    errs = []
    raw = io.open(p, encoding='utf-8', errors='replace').read()
    code = strip_code(raw)
    # 1) 括号平衡
    stack = []
    for idx, ch in enumerate(code):
        if ch in OPEN:
            stack.append((ch, idx))
        elif ch in CLOSE:
            if not stack:
                errs.append(f'{p}: 多余的 {ch!r} @ 第 {code[:idx].count(chr(10))+1} 行')
                break
            op, oi = stack.pop()
            if OPEN[op] != ch:
                errs.append(f'{p}: {op!r} 与 {ch!r} 不匹配 @ 第 {code[:idx].count(chr(10))+1} 行')
                break
    if stack:
        op, oi = stack[-1]
        errs.append(f'{p}: 未闭合的 {op!r} @ 第 {code[:oi].count(chr(10))+1} 行')
    # 2) 粘贴残留：上一行以 ; 结束，本行以 : ) , ? 开头
    lines = code.splitlines()
    for i in range(1, len(lines)):
        cur = lines[i].strip()
        prev = lines[i - 1].strip()
        if not cur or not prev:
            continue
        if prev.endswith(';') and cur[0] in ':),?':
            errs.append(f'{p}:{i+1}: 疑似粘贴残留，行首 {cur[0]!r} ⇒ {cur[:90]!r}')
    # 说明：不做 #include 存在性检查——CANN 头（register/…、kernel_operator.h）与本机
    #   没有的平台目录布局（../op_kernel/…）在变体目录里必然"不存在"，只会产生噪声。
    return errs


def main(d):
    d = Path(d)
    files = sorted(list(d.glob('*.cpp')) + list(d.glob('*.h')))
    errs = []
    for f in files:
        errs += check_file(f)
    for e in errs:
        print('  ' + e)
    print(f'  [{d.name}] {len(files)} 个文件，{len(errs)} 处问题')
    return 0 if not errs else 1


if __name__ == '__main__':
    rc = 0
    for d in sys.argv[1:]:
        rc |= main(d)
    sys.exit(rc)
