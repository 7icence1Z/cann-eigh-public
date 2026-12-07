import numpy as np
def v8_jacobi(A, tol=1e-7, maxsweeps=400):
    n=A.shape[0]; a=np.array(A,dtype=np.float32).copy(); Q=np.eye(n,dtype=np.float32)
    for sw in range(maxsweeps):
        off2=0.0; normA=0.0
        for i in range(n):
            for j in range(n):
                v=float(a[i,j])
                if i==j: normA+=v*v
                elif i<j: off2+=2.0*v*v
        normA=float(np.sqrt(normA))
        if float(np.sqrt(off2)) <= tol*normA: break
        for p in range(n-1):
            for q in range(p+1,n):
                apq=float(a[p,q])
                if apq==0.0: continue
                app=float(a[p,p]); aqq=float(a[q,q])
                tau=(aqq-app)/(2.0*apq); at=abs(tau)
                h=at*np.sqrt(1.0+1.0/(at*at)) if at>1.0 else float(np.sqrt(1.0+at*at))
                t=1.0/(at+h)
                if tau<0.0: t=-t
                c=1.0/float(np.sqrt(1.0+t*t)); s=t*c
                a[p,p]=np.float32(app-t*apq); a[q,q]=np.float32(aqq+t*apq)
                for k in range(n):
                    if k==p or k==q: continue
                    akp=float(a[k,p]); akq=float(a[k,q])
                    nkp=np.float32(c*akp-s*akq); nkq=np.float32(s*akp+c*akq)
                    a[k,p]=nkp; a[p,k]=nkp; a[k,q]=nkq; a[q,k]=nkq
                a[p,q]=np.float32(0.0); a[q,p]=np.float32(0.0)
                for k in range(n):
                    vkp=float(Q[k,p]); vkq=float(Q[k,q])
                    Q[k,p]=np.float32(c*vkp-s*vkq); Q[k,q]=np.float32(s*vkp+c*vkq)
    w=np.diag(a).astype(np.float64).copy()
    for j in range(n):
        for k in range(j):
            d=float(np.dot(Q[:,k],Q[:,j])); Q[:,j]=Q[:,j]-np.float32(d)*Q[:,k]
        nrm=float(np.linalg.norm(Q[:,j]))
        if nrm>0: Q[:,j]=Q[:,j]/np.float32(nrm)
    idx=np.argsort(w); return w[idx], Q[:,idx]

rng=np.random.default_rng(20261012)
print("=== v8(串行Jacobi,f32) vs 各候选：符号差列数（平台读数 n=16 时应 ~6）===")
for n in (15,16,24):
    for t in range(3):
        X=rng.standard_normal((n,n)); A=((X+X.T)/2)
        A32=A.astype(np.float32); A64=A.astype(np.float64)
        wv8,Qv8=v8_jacobi(A32)
        import scipy.linalg as sla
        line=[]
        cands=[("np(A32)",np.linalg.eigh(A32)[1]),
               ("np(A64)",np.linalg.eigh(A64)[1]),
               ("sla64ev",sla.eigh(A64,driver='ev')[1]),
               ("sla32ev",sla.eigh(A32,driver='ev')[1])]
        for tag,Qg in cands:
            ref=Qg.astype(np.float64)
            dots=np.array([np.dot(ref[:,j],Qv8[:,j]) for j in range(n)])
            neg=int((dots<0).sum())
            mism=float((~np.isclose(Qv8,ref,rtol=5e-3,atol=5e-3)).mean())
            line.append(f"{tag}: neg={neg:2d}/{n} mism={mism:.3f}")
        print(f" n={n:3d} t={t}  "+" | ".join(line))
