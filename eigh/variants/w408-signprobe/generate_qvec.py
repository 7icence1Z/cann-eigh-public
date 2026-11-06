"""w386 Tier-1 emission: same Df DAG as w384/w385, two lane groups instead of four.

Bitwise-neutral by construction -- the DAG of scalar ops is *identical* to
w383/w385 (same formula, same operand order, same rounding); only the emitted
instruction stream changes:

  * limb stride 128 floats (2 lane groups of 64 columns) instead of 256, so one
    instruction can cover two matrix columns at once (w385 covered four);
  * the lane count W is a runtime parameter, so the same body serves the
    2-column pass (W=128) and the remainder pass (W=64);
  * one PipeBarrier<PIPE_V> at function entry instead of one per dependency
    level (293 per QvMul in w383).
"""
import json
from collections import Counter

STRIDE = 128          # limb stride in floats (2 lane groups of 64 columns)
OA, OB, OO = 1_000_000, 2_000_000, 3_000_000


class Graph:
    def __init__(self): self.nodes = []; self.ids = {}

    def node(self, op, *args):
        key = (op, *args)
        if key not in self.ids:
            self.ids[key] = len(self.nodes); self.nodes.append(key)
        return Value(self, self.ids[key])


class Value:
    def __init__(self, g, i): self.g = g; self.i = i

    def binary(self, op, b):
        if not isinstance(b, Value): b = self.g.node('constant', float(b))
        return self.g.node(op, self.i, b.i)

    def __add__(self, b): return self.binary('Add', b)
    def __sub__(self, b): return self.binary('Sub', b)
    def __mul__(self, b): return self.binary('Mul', b)
    def __neg__(self): return self * -1.0


def ts(a, b):
    h = a + b; bv = h - a; av = h - bv
    return h, (a - av) + (b - bv)


def qs(a, b):
    h = a + b
    return h, b - (h - a)


def tp(a, b):
    p = a * b; ca = a * 4097.0; ah = ca - (ca - a); al = a - ah
    cb = b * 4097.0; bh = cb - (cb - b); bl = b - bh
    return p, (((ah * bh - p) + ah * bl) + al * bh) + al * bl


def tfadd(a, b):
    sh, sl = ts(a[0], b[0]); th, tl = ts(a[1], b[1]); qh, ql = qs(sh, sl + th)
    return qs(qh, ql + tl)


def tfaddf(a, b):
    h, l = ts(a[0], b)
    return ts(h, l + a[1])


def tfmul(a, b):
    ph, pl = tp(a[0], b[0]); u = tfadd(tp(a[0], b[1]), tp(a[1], b[0]))
    sh, sl = tfaddf((ph, pl), u[0])
    return ts(sh, sl + u[1])


def ts2(a, b):
    h0, t0 = ts(a[0], b[0]); h1, t1 = ts(a[1], b[1]); q, r0 = ts(h1, t1)
    q, r1 = ts(t0, q); q, sl = ts(h0, q)
    return (q, sl), (r1, r0)


def dfadd(a, b):
    s, e = ts2(a[:2], b[:2]); t = tfadd(a[2:], b[2:]); lo = tfadd(e, t); hi = tfadd(s, lo)
    diff = tfadd(hi, tuple(-x for x in s)); low = tfadd(lo, tuple(-x for x in diff))
    return (*hi, *low)


def dfmul(a, b):
    zero = a[0].g.node('constant', 0.0)
    pack = lambda x: (*x, zero, zero)
    main = tp(a[0], b[0])
    c = dfadd(pack(tp(a[0], b[1])), pack(tp(a[1], b[0])))
    c = dfadd(c, pack(tp(a[1], b[1])))
    c = dfadd(c, pack(tfmul(a[:2], b[2:])))
    c = dfadd(pack(tfmul(a[2:], b[:2])), c)
    return dfadd(pack(main), c)


def build(operation):
    g = Graph()
    a = tuple(g.node('input', 'a', i) for i in range(4))
    b = tuple(g.node('input', 'b', i) for i in range(4))
    result = operation(a, b)
    needed = set()

    def visit(i):
        if i in needed: return
        needed.add(i); op, *args = g.nodes[i]
        if op in ('Add', 'Sub', 'Mul'):
            for j in args: visit(j)
    for x in result: visit(x.i)
    return g, needed, result


def level_schedule(g, needed, result):
    """w383's scheduler, verbatim: LIFO slot reuse, one pass per dependency level."""
    uses = Counter(x.i for x in result)
    for i in needed:
        op, *args = g.nodes[i]
        if op in ('Add', 'Sub', 'Mul'): uses.update(args)
    depth = {}
    for i, (op, *args) in enumerate(g.nodes):
        depth[i] = 1 + max(depth[j] for j in args) if op in ('Add', 'Sub', 'Mul') else 0
    loc = {}; free = []; retired = []; slots = 0; cur = -1
    instrs = []          # (level, text)
    for i in sorted(needed, key=lambda i: (depth[i], i)):
        op, *args = g.nodes[i]
        if depth[i] != cur:
            cur = depth[i]; free.extend(retired); retired = []
        if op == 'input':
            loc[i] = (OA if args[0] == 'a' else OB) + args[1] * STRIDE
            continue
        slot = free.pop() if free else slots
        if slot == slots: slots += 1
        loc[i] = slot * STRIDE
        if op == 'constant':
            instrs.append((cur, f'AscendC::Duplicate(m[s+{loc[i]}], {args[0]:.1f}f, W);'))
            continue
        if op == 'Mul' and any(g.nodes[j][0] == 'constant' for j in args):
            ci = args[0] if g.nodes[args[0]][0] == 'constant' else args[1]
            oi = args[1] if ci == args[0] else args[0]
            instrs.append((cur, f'AscendC::Muls(m[s+{loc[i]}], {tok(loc[oi])}, '
                                f'{g.nodes[ci][1]:.1f}f, W);'))
        else:
            instrs.append((cur, f'AscendC::{op}(m[s+{loc[i]}], {tok(loc[args[0]])}, '
                                f'{tok(loc[args[1]])}, W);'))
        for j in args:
            uses[j] -= 1
            if uses[j] == 0 and g.nodes[j][0] != 'input':
                retired.append(loc[j] // STRIDE)
    return instrs, slots, [loc[x.i] for x in result]


def tok(t):
    if t >= OO: return f'm[o+{t - OO}]'
    if t >= OB: return f'm[b+{t - OB}]'
    if t >= OA: return f'm[a+{t - OA}]'
    return f'm[s+{t}]'


HEAD = ('__aicore__ inline void {name}(LocalTensor<float>& m, int64_t o, int64_t a,\n'
        '                                int64_t b, int64_t s, int64_t W) {{\n'
        '    AscendC::PipeBarrier<PIPE_V>();\n')


def emit(name, operation):
    g, needed, result = build(operation)
    instrs, slots, rslots = level_schedule(g, needed, result)
    body = [t for _, t in instrs]
    for limb, t in enumerate(rslots):
        body.append(f'    AscendC::Muls(m[o+{limb*STRIDE}], {tok(t)}, 1.0f, W);')
    code = (f'// w386 {name}: W lanes per instruction, limb stride {STRIDE}; '
            f'{len(body)} instructions, 1 pipe barrier.\n')
    code += HEAD.format(name=name) + ''.join('    ' + l + '\n' for l in body) + '}\n'
    return code, dict(name=name, instructions=len(body), barriers=1, slots=slots)


def generate():
    codes = []; meta = []
    for base, operation in [('Add', dfadd),
                            ('Sub', lambda a, b: dfadd(a, tuple(-x for x in b))),
                            ('Mul', dfmul)]:
        code, rec = emit('Qv' + base, operation)
        codes.append(code); meta.append(rec)
    return '\n'.join(codes), meta


if __name__ == '__main__':
    code, meta = generate()
    from pathlib import Path
    Path(__file__).with_name('qvec_w386.h').write_text(code, encoding='utf8')
    print(json.dumps(meta, indent=1))
