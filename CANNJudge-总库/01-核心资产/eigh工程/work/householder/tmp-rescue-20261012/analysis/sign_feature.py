import numpy as np
exec(open('/tmp/v8_symbol_stat.py').read().split('rng=np.random.default_rng')[0])  # 复用 v8_jacobi
rng=np.random.default_rng(20261012)
print("=== 反符号列的特征分析（v8 等价实现 vs numpy，n=16）===")
print("列j: 是否反符号 | |q|最大元位置(v8/np) | q[0]符号(v8/np) | λ间隔 | 该列尾部元素|q|最小值")
for t in range(4):
    n=16
    X=rng.standard_normal((n,n)); A=((X+X.T)/2).astype(np.float32)
    wv8,Qv8=v8_jacobi(A)
    wnp,Qnp=np.linalg.eigh(A)
    ref=Qnp.astype(np.float64); Qf=Qv8.astype(np.float64)
    flags=[]
    for j in range(n):
        d=float(np.dot(ref[:,j],Qf[:,j])); neg=d<0
        kmax_v8=int(np.argmax(np.abs(Qf[:,j]))); kmax_np=int(np.argmax(np.abs(ref[:,j])))
        s0_v8='+' if Qf[0,j]>=0 else '-'; s0_np='+' if ref[0,j]>=0 else '-'
        gap=float(wnp[j]-wnp[j-1]) if j>0 else float('inf')
        minabs=float(np.min(np.abs(Qf[:,j])))
        flags.append((j,neg,kmax_v8,kmax_np,s0_v8,s0_np,gap,minabs))
    negs=[f for f in flags if f[1]]
    print(f"--- t={t}: 反符号 {len(negs)}/{n} 列, 反符号列号={[f[0] for f in negs]}")
    print(f"    v8 q[0]符号为负的列={[f[0] for f in flags if f[4]=='-']}  (numpy 侧={[f[0] for f in flags if f[5]=='-']})")
    print(f"    反符号列中 q[0] 符号: v8={[f[4] for f in negs]} np={[f[5] for f in negs]}")
