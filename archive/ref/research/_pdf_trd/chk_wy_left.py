import numpy as np
rng=np.random.default_rng(7)
def house(x):
    v=x.astype(float).copy(); s=np.linalg.norm(x); v[0]+= s if v[0]>=0 else -s
    v=v/v[0]; return v, 2.0/(v@v)
def compact_wy(V,taus):
    k=V.shape[1]; T=np.zeros((k,k))
    for j in range(k):
        if j>0: T[:j,j]=-taus[j]*(T[:j,:j]@(V[:,:j].T@V[:,j]))
        T[j,j]=taus[j]
    return T
n,k=10,5
Hs,Vs,ts=[],[],[]
for i in range(k):
    v,tau=house(rng.standard_normal(n-i)); idx=slice(i,n)
    H=np.eye(n); H[idx,idx]-=tau*np.outer(v,v); Hs.append(H)
    vv=np.zeros(n); vv[idx]=v; Vs.append(vv); ts.append(tau)
V=np.column_stack(Vs); ts=np.array(ts)
P=np.eye(n)
for H in Hs: P=P@H
A=rng.standard_normal((n,n))
def apply_left_blocks(A,V,ts,nb,reverse):
    m=V.shape[1]; starts=list(range(0,m,nb))
    for s in (reversed(starts) if reverse else starts):
        blk=V[:,s:s+nb]; tb=compact_wy(blk,ts[s:s+nb])
        A=A-V@(np.zeros(0) if False else np.zeros(0)) if False else A
        # apply block to the left: A <- A - blk * tb * (blk^T A)  is WRONG for non-trailing blocks;
        # correct: P_k acts first -> only valid when blocks are processed in reverse order and each
        # block is applied on the left to the *current* A with its own V,T.
        A=A-blk@(tb@(blk.T@A))
    return A
for nb in (1,2,5):
    ef=apply_left_blocks(A,V,ts,nb,False); er=apply_left_blocks(A,V,ts,nb,True)
    print(f"nb={nb}: forward-block err={np.abs(ef-P@A).max():.3e}   reversed-block err={np.abs(er-P@A).max():.3e}")
