#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
count_stmts.py -- static AscendC-API census for linalg_eigh.cpp (W571y_SMALLN_AUDIT)

What it does
  1. strips comments / string literals (keeps line numbers)
  2. finds every function definition (`__aicore__` ... `{` ... matching `}`)
  3. counts identifier(  occurrences per token class, split into
        - whole body
        - inside a for/while loop  (approximate: brace-matched loop block)
        - line list (for file:line evidence)
  4. separates "vector op" tokens from "scalar/glue" tokens
  5. can sum a named set of functions to emulate one execution path

Usage
  py -3 count_stmts.py <kernel.cpp>                      # full function table
  py -3 count_stmts.py <kernel.cpp> --func M1DALineSolve # one function, per-token lines
  py -3 count_stmts.py <kernel.cpp> --path 'M1DALineSolve,M1DALineInvit'   # path sum
  py -3 count_stmts.py <kernel.cpp> --json out.json
Read-only: never writes the kernel.
"""
import re, sys, json, argparse

VEC = {  # vector instructions (one issued statement drives <= 64 lanes)
    'Add', 'Sub', 'Mul', 'Div', 'Max', 'Min', 'Exp', 'Ln', 'Sqrt', 'Rsqrt', 'Abs', 'Reciprocal',
    'Adds', 'Muls', 'Maxs', 'Mins', 'Axpy', 'MulAddDst', 'Fma', 'Compare', 'Select', 'Gather',
    'Duplicate', 'Cast', 'ReduceSum', 'ReduceMax', 'ReduceMin', 'WholeReduceSum', 'WholeReduceMax',
    'BlockReduceSum', 'BlockReduceMax', 'Transpose', 'Brcb', 'Copy', 'Mmad', 'And', 'Or', 'Not',
    'ShiftLeft', 'ShiftRight', 'LeakyRelu', 'Power', 'Lgamma', 'Xor', 'AddRelu', 'SubRelu',
    'MulAddDstHalf', 'MulsCast', 'AddsCast', 'VectorPadding', 'Sort32', 'MrgSort4', 'GetSortLen',
    'vAdd', 'vSub', 'vMul', 'vDiv', 'vMax', 'vMin',
}
SCALAR = {  # scalar UB / GM access and scalar math: 1 element / 1 dependency each
    'GetValue', 'SetValue', 'SqrtScalar', 'M1DSmAbs', 'M1DAHyp', 'M1DSmHyp', 'EighAbsF',
    'M1DDlartg', 'M1DDlaev2', 'df_set', 'tf_set', 'tf_get', 'tf_le',
}
SYNC = {'PipeBarrier', 'SetFlag', 'WaitFlag', 'SyncAll', 'CrossCoreSetFlag', 'CrossCoreWaitFlag',
        'SetSyncBaseAddr', 'DataSyncBarrier', 'SyncAllCore'}
MOVE = {'DataCopy', 'DataCopyPad', 'DataCopyExtParams', 'DataCopyPadExtParams', 'Copy',
        'DataCopyUB2L1', 'DataCopyL12UB', 'InitConstValue', 'SetAtomicAdd', 'SetAtomicNone'}

ALL_KNOWN = VEC | SCALAR | SYNC | MOVE


def strip(src):
    """blank out comments and string/char literals, preserving length & newlines"""
    out = []
    i, n = 0, len(src)
    mode = None
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ''
        if mode is None:
            if c == '/' and nxt == '/':
                mode = 'line'; out.append('  '); i += 2; continue
            if c == '/' and nxt == '*':
                mode = 'block'; out.append('  '); i += 2; continue
            if c == '"':
                mode = 'str'; out.append(' '); i += 1; continue
            if c == "'":
                mode = 'chr'; out.append(' '); i += 1; continue
            out.append(c); i += 1; continue
        if mode == 'line':
            if c == '\n':
                mode = None; out.append('\n')
            else:
                out.append(' ')
            i += 1; continue
        if mode == 'block':
            if c == '*' and nxt == '/':
                mode = None; out.append('  '); i += 2; continue
            out.append('\n' if c == '\n' else ' '); i += 1; continue
        if mode in ('str', 'chr'):
            if c == '\\':
                out.append(' '); out.append(' ' if nxt != '\n' else '\n'); i += 2; continue
            if (mode == 'str' and c == '"') or (mode == 'chr' and c == "'"):
                mode = None
            out.append('\n' if c == '\n' else ' '); i += 1; continue
    return ''.join(out)


def match_brace(s, i):
    """s[i]=='(' -> index of matching ')'; depth aware"""
    depth = 0
    while i < len(s):
        if s[i] == '(':
            depth += 1
        elif s[i] == ')':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def match_body(s, i):
    """s[i]=='{' -> index of matching '}'"""
    depth = 0
    while i < len(s):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


FUNC_RE = re.compile(r'^(?:[ \t]*(?:template[^\n]*\n[ \t]*)?)(?:__aicore__|__aicore__\s+inline)?[ \t]*'
                     r'(?:inline\s+)?(?:static\s+)?(?:constexpr\s+)?'
                     r'[A-Za-z_][\w:<>,\s\*&]*?[ \t]+([A-Za-z_]\w*)[ \t]*\(', re.M)


def find_functions(s):
    """naive but stable: a line that starts a definition and whose '(' ... ')' is followed by '{'"""
    funcs = []
    for m in FUNC_RE.finditer(s):
        name = m.group(1)
        popen = s.rfind('(', m.start(), m.end())
        if popen < 0:
            continue
        pclose = match_brace(s, popen)
        if pclose < 0:
            continue
        j = pclose + 1
        while j < len(s) and s[j] in ' \t\r\n':
            j += 1
        if j >= len(s) or s[j] != '{':
            continue
        bend = match_body(s, j)
        if bend < 0:
            continue
        # reject `if(...)  {` / `for(...)` style
        head = s[max(0, m.start() - 40):m.start()]
        if re.search(r'\b(if|for|while|switch)\s*$', head):
            continue
        funcs.append((name, m.start(), j, bend))
    # dedupe by (name, body start)
    seen, out = set(), []
    for f in funcs:
        k = (f[0], f[2])
        if k in seen:
            continue
        seen.add(k)
        out.append(f)
    return out


def loop_ranges(s, a, b):
    """brace-matched for/while blocks inside [a,b)"""
    rngs = []
    for m in re.finditer(r'\b(for|while)\s*\(', s[a:b]):
        popen = a + m.end() - 1
        pclose = match_brace(s, popen)
        if pclose < 0:
            continue
        j = pclose + 1
        while j < len(s) and s[j] in ' \t\r\n':
            j += 1
        if j >= len(s) or s[j] != '{':
            # single statement loop: cover until ';'
            semi = s.find(';', j)
            if 0 < semi < b:
                rngs.append((j, semi))
            continue
        bend = match_body(s, j)
        if bend < 0 or bend > b:
            continue
        rngs.append((j, bend))
    return rngs


def lineno(s, idx):
    return s.count('\n', 0, idx) + 1


TOK_RE = re.compile(r'(?<![\w>.])([A-Za-z_]\w*)\s*\(')


def census(s, a, b, loops):
    res = {}
    for m in TOK_RE.finditer(s, a, b):
        tok = m.group(1)
        if tok not in ALL_KNOWN:
            continue
        pos = m.start(1)          # finditer(s,a,b) already yields absolute offsets
        inloop = any(lo <= pos <= hi for lo, hi in loops)
        d = res.setdefault(tok, {'all': 0, 'loop': 0, 'lines': []})
        d['all'] += 1
        if inloop:
            d['loop'] += 1
        d['lines'].append(lineno(s, pos))
    return res


def cls_of(tok):
    if tok in VEC:
        return 'vec'
    if tok in SCALAR:
        return 'scalar'
    if tok in SYNC:
        return 'sync'
    if tok in MOVE:
        return 'move'
    return '?'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kernel')
    ap.add_argument('--func', default=None)
    ap.add_argument('--path', default=None)
    ap.add_argument('--json', default=None)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    src = open(a.kernel, 'r', encoding='utf-8', errors='replace').read()
    s = strip(src)
    funcs = find_functions(s)
    table = {}
    for name, fstart, bstart, bend in funcs:
        loops = loop_ranges(s, bstart, bend)
        table.setdefault(name, []).append({
            'line': lineno(s, bstart),
            'endline': lineno(s, bend),
            'lines': lineno(s, bend) - lineno(s, bstart) + 1,
            'loops': len(loops),
            'tokens': census(s, bstart, bend, loops),
        })

    def summarize(tokens):
        agg = {'vec': 0, 'scalar': 0, 'sync': 0, 'move': 0}
        loopagg = dict(agg)
        for t, d in tokens.items():
            c = cls_of(t)
            agg[c] = agg.get(c, 0) + d['all']
            loopagg[c] = loopagg.get(c, 0) + d['loop']
        return agg, loopagg

    if a.func:
        hits = table.get(a.func)
        if not hits:
            print('no such function')
            return 1
        for h in hits:
            agg, loopagg = summarize(h['tokens'])
            print(f"== {a.func}  L{h['line']}-{h['endline']} ({h['lines']} lines, {h['loops']} loop blocks)")
            print(f"   totals all={agg}  in-loop={loopagg}")
            print('   %-22s %5s %7s %7s  %s' % ('token', 'cls', 'all', 'loop', 'lines'))
            for t, d in sorted(h['tokens'].items(), key=lambda kv: -kv[1]['all']):
                ln = ','.join(str(x) for x in d['lines'][:24])
                if len(d['lines']) > 24:
                    ln += f' ...(+{len(d["lines"])-24})'
                print('   %-22s %5s %7d %7d  %s' % (t, cls_of(t), d['all'], d['loop'], ln))
        return 0

    if not a.quiet:
        print('%-34s %5s %5s %5s %5s %5s %5s %5s %5s %5s' %
              ('function', 'line', 'loc', 'loop', 'vec', 'vecLp', 'sca', 'scaLp', 'sync', 'move'))
        for name, hits in sorted(table.items(), key=lambda kv: kv[1][0]['line']):
            for h in hits:
                agg, loopagg = summarize(h['tokens'])
                print('%-34s %5d %5d %5d %5d %5d %5d %5d %5d %5d' %
                      (name, h['line'], h['lines'], h['loops'],
                       agg['vec'], loopagg['vec'], agg['scalar'], loopagg['scalar'],
                       agg['sync'], agg['move']))

    if a.path:
        names = [x.strip() for x in a.path.split(',') if x.strip()]
        tot = {'vec': 0, 'scalar': 0, 'sync': 0, 'move': 0}
        print('\n== PATH SUM ==')
        for nm in names:
            if nm not in table:
                print(f'  !! missing {nm}')
                continue
            for h in table[nm]:
                agg, loopagg = summarize(h['tokens'])
                for k in tot:
                    tot[k] += agg[k]
                print('  %-30s L%-6d vec=%-5d sca=%-5d sync=%-4d move=%-4d  (in-loop vec=%d sca=%d)'
                      % (nm, h['line'], agg['vec'], agg['scalar'], agg['sync'], agg['move'],
                         loopagg['vec'], loopagg['scalar']))
        print('  TOTAL', tot, ' stmt-sum(vec+sca+sync+move)=', sum(tot.values()))

    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(table, f, ensure_ascii=False, indent=1)
        print('\nwrote', a.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
