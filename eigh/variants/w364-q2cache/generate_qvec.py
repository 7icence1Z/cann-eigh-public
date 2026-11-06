"""Emit fixed 64-lane equivalents of existing scalar Df arithmetic, no reassociation."""
from collections import Counter

class Graph:
    def __init__(self):self.nodes=[];self.ids={}
    def node(self,op,*args):
        key=(op,*args)
        if key not in self.ids:self.ids[key]=len(self.nodes);self.nodes.append(key)
        return Value(self,self.ids[key])

class Value:
    def __init__(self,g,i):self.g=g;self.i=i
    def binary(self,op,b):
        if not isinstance(b,Value):b=self.g.node('constant',float(b))
        return self.g.node(op,self.i,b.i)
    def __add__(self,b):return self.binary('Add',b)
    def __sub__(self,b):return self.binary('Sub',b)
    def __mul__(self,b):return self.binary('Mul',b)
    def __neg__(self):return self*-1.0

def ts(a,b):
    h=a+b;bv=h-a;av=h-bv
    return h,(a-av)+(b-bv)

def qs(a,b):
    h=a+b
    return h,b-(h-a)

def tp(a,b):
    p=a*b;ca=a*4097.0;ah=ca-(ca-a);al=a-ah;cb=b*4097.0;bh=cb-(cb-b);bl=b-bh
    return p,(((ah*bh-p)+ah*bl)+al*bh)+al*bl

def tfadd(a,b):
    sh,sl=ts(a[0],b[0]);th,tl=ts(a[1],b[1]);qh,ql=qs(sh,sl+th)
    return qs(qh,ql+tl)

def tfaddf(a,b):
    h,l=ts(a[0],b)
    return ts(h,l+a[1])

def tfmul(a,b):
    ph,pl=tp(a[0],b[0]);u=tfadd(tp(a[0],b[1]),tp(a[1],b[0]));sh,sl=tfaddf((ph,pl),u[0])
    return ts(sh,sl+u[1])

def ts2(a,b):
    h0,t0=ts(a[0],b[0]);h1,t1=ts(a[1],b[1]);q,r0=ts(h1,t1);q,r1=ts(t0,q);q,sl=ts(h0,q)
    return (q,sl),(r1,r0)

def dfadd(a,b):
    s,e=ts2(a[:2],b[:2]);t=tfadd(a[2:],b[2:]);lo=tfadd(e,t);hi=tfadd(s,lo)
    diff=tfadd(hi,tuple(-x for x in s));low=tfadd(lo,tuple(-x for x in diff))
    return (*hi,*low)

def dfmul(a,b):
    zero=a[0].g.node('constant',0.0)
    pack=lambda x:(*x,zero,zero)
    main=tp(a[0],b[0]);c=dfadd(pack(tp(a[0],b[1])),pack(tp(a[1],b[0])))
    c=dfadd(c,pack(tp(a[1],b[1])))
    c=dfadd(c,pack(tfmul(a[:2],b[2:])))
    c=dfadd(c,pack(tfmul(a[2:],b[:2])))
    return dfadd(pack(main),c)

def emit(name,operation):
    g=Graph();a=tuple(g.node('input','a',i) for i in range(4));b=tuple(g.node('input','b',i) for i in range(4))
    result=operation(a,b);needed=set()
    def visit(i):
        if i in needed:return
        needed.add(i);op,*args=g.nodes[i]
        if op in ('Add','Sub','Mul'):
            for j in args:visit(j)
    for x in result:visit(x.i)
    uses=Counter(x.i for x in result)
    for i in needed:
        op,*args=g.nodes[i]
        if op in ('Add','Sub','Mul'):uses.update(args)
    depth={}
    for i,(op,*args) in enumerate(g.nodes):
        depth[i]=1+max(depth[j] for j in args) if op in ('Add','Sub','Mul') else 0
    locations={};free=[];retired=[];slots=0;lines=['    AscendC::PipeBarrier<PIPE_V>();']
    barriers=1;instructions=0;current_depth=0
    for i in sorted(needed,key=lambda i:(depth[i],i)):
        op,*args=g.nodes[i]
        if depth[i]!=current_depth:
            lines.append('    AscendC::PipeBarrier<PIPE_V>();');barriers+=1
            current_depth=depth[i];free.extend(retired);retired=[]
        if op=='input':locations[i]=f'm[{args[0]}+{args[1]*64}]';continue
        slot=free.pop() if free else slots
        if slot==slots:slots+=1
        dst=f'm[s+{slot*64}]';locations[i]=dst
        if op=='constant':line=f'AscendC::Duplicate({dst}, {args[0]:.1f}f, 64);'
        elif op=='Mul' and any(g.nodes[j][0]=='constant' for j in args):
            const,other=(args[0],args[1]) if g.nodes[args[0]][0]=='constant' else (args[1],args[0])
            line=f'AscendC::Muls({dst}, {locations[other]}, {g.nodes[const][1]:.1f}f, 64);'
        else:
            line=f'AscendC::{op}({dst}, {locations[args[0]]}, {locations[args[1]]}, 64);'
        lines.append('    '+line);instructions+=1
        if op in ('Add','Sub','Mul'):
            for j in args:
                uses[j]-=1
                if uses[j]==0 and g.nodes[j][0]!='input':retired.append(int(locations[j].split('+')[1].split(']')[0])//64)
    lines.append('    AscendC::PipeBarrier<PIPE_V>();');barriers+=1
    for limb,x in enumerate(result):
        lines.append(f'    AscendC::Muls(m[o+{limb*64}], {locations[x.i]}, 1.0f, 64);');instructions+=1
    lines.append('    AscendC::PipeBarrier<PIPE_V>();');barriers+=1
    code=f'// Generated from scalar Df {name}; scratch {slots} x 64 floats.\n'
    code+=f'__aicore__ inline void Qv{name}(LocalTensor<float>& m, int64_t o, int64_t a, int64_t b, int64_t s) {{\n'
    return code+'\n'.join(lines)+'\n}\n',dict(name=name,scratch_floats=slots*64,instructions=instructions,pipe_v_barriers=barriers)

def generate():
    codes=[];meta=[]
    for name,operation in [('Add',dfadd),('Sub',lambda a,b:dfadd(a,tuple(-x for x in b))),('Mul',dfmul)]:
        code,record=emit(name,operation);codes.append(code);meta.append(record)
    return '\n'.join(codes),meta

if __name__=='__main__':
    import json
    from pathlib import Path
    code,meta=generate();Path(__file__).with_name('w325-qvec-generated.h').write_text(code,encoding='utf8')
    print(json.dumps(meta,indent=2))
