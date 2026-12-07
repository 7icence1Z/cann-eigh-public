import numpy as np
def v8_jacobi64(A, tol=1e-15, maxsweeps=200):
    """与 v8 相同的串行 Jacobi，但全程 float64（检验"仅提精度"能否对齐 numpy 符号）"""
    n=A.shape[0]; a=np.array(A,dtype=np.float64).copy(); Q=np.eye(n,dtype=np.float64)
    for sw in range(maxsweeps):
        off2=0.0; normA=0.0
        for i in range(n):
            for j in range(n):
                v=a[i,j]
                if i==j: normA+=v*v
                elif i<j: off2+=2.0*v*v
        if np.sqrt(off2) <= tol*np.sqrt(normA): break
        for p in range(n-1):
            for q in range(p+1,n):
                apq=a[p,q]
                if apq==0.0: continue
                app=a[p,p]; aqq=a[q,q]
                tau=(aqq-app)/(2.0*apq); at=abs(tau)
                h=at*np.sqrt(1.0+1.0/(at*at)) if at>1.0 else np.sqrt(1.0+at*at)
                t=1.0/(at+h)
                if tau<0.0: t=-t
                c=1.0/np.sqrt(1.0+t*t); s=t*c
                a[p,p]=app-t*apq; a[q,q]=aqq+t*apq
                for k in range(n):
                    if k==p or k==q: continue
                    akp=a[k,p]; akq=a[k,q]
                    nkp=c*akp-s*akq; nkq=s*akp+c*akq
                    a[k,p]=nkp; a[p,k]=nkp; a[k,q]=nkq; a[q,k]=nkq
                a[p,q]=0.0; a[q,p]=0.0
                for k in range(n):
                    vkp=Q[k,p]; vkq=Q[k,q]
                    Q[k,p]=c*vkp-s*vkq; Q[k,q]=s*vkp+c*vkq
    w=np.diag(a).copy()
    for j in range(n):
        for k in range(j):
            Q[:,j]-=float(np.dot(Q[:,k],Q[:,j]))*Q[:,k]
        nrm=np.linalg.norm(Q[:,j])
        if nrm>0: Q[:,j]/=nrm
    idx=np.argsort(w); return w[idx], Q[:,idx]

rng=np.random.default_rng(20261012)
print("=== 仅提精度（f64 Jacobi, 算法不变）vs numpy 的符号差 ===")
for n in (15,16):
    for t in range(3):
        X=rng.standard_normal((n,n)); A=((X+X.T)/2)
        A32=A.astype(np.float32); A64=A.astype(np.float64)
        wj,Qj=v8_jacobi64(A32)           # 输入 f32（同平台），内部 f64 迭代
        wj64,Qj64=v8_jacobi64(A64)
        import scipy.linalg as sla
        for tag,Qg in (("np(A32)",np.linalg.eigh(A32)[1]),("sla64ev",sla.eigh(A64,driver='ev')[1])):
            ref=Qg.astype(np.float64)
            for tag2,Qx in (("jac64(in=f32)",Qj),("jac64(in=f64)",Qj64)):
                dots=np.array([np.dot(ref[:,j],Qx[:,j]) for j in range(n)])
                neg=int((dots<0).sum())
                mism=float((~np.isclose(Qx,ref,rtol=5e-3,atol=5e-3)).mean())
                print(f" n={n} t={t} {tag:9s} {tag2:15s}: sign_neg={neg:2d}/{n} mism={mism:.3f}")
