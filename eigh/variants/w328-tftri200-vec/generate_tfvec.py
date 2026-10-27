"""Reuse the verified expression scheduler for fixed-64-lane TwoFloat operations."""
from generate_qvec import emit,tfadd,tfmul

def generate():
    code=[];meta=[]
    for name,op in [('TfAdd',lambda a,b:tfadd(a[:2],b[:2])),
                    ('TfSub',lambda a,b:tfadd(a[:2],tuple(-x for x in b[:2]))),
                    ('TfMul',lambda a,b:tfmul(a[:2],b[:2]))]:
        s,r=emit(name,op);code.append(s);meta.append(r)
    return '\n'.join(code),meta

if __name__=='__main__':
    import json
    print(json.dumps(generate()[1],indent=2))
