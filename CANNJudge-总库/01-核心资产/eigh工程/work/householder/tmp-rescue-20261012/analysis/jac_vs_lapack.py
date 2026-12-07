import numpy as np
def jacobi(A, tolfrac=1e-16, maxsweep=200):
    n=A.shape[0]; a=A.copy(); V=np.eye(n, dtype=A.dtype)
    dt=A.dtype
    for sweep in range(maxsweep):
        off=np.sum(np.triu(a,1)**2)
        if off<=tolfrac*np.sum(a*a): break
        for p in range(n-1):
            for q in range(p+1,n):
                apq=a[p,q]
                if apq==0: continue
                app,aqq=a[p,p],a[q,q]
                tau=(aqq-app)/(2.0*apq)
                if tau>=0: t=1.0/(tau+np.sqrt(1.0+tau*tau))
                else:       t=-1.0/(-tau+np.sqrt(1.0+tau*tau))
                c=1.0/np.sqrt(1.0+t*t); s=t*c
                for k in range(n):
                    akp=a[k,p]; akq=a[k,q]
                    a[k,p]=c*akp-s*akq; a[k,q]=s*akp+c*akq
                for k in range(n):
                    akp=a[p,k]; akq=a[q,k]
                    a[p,k]=c*akp-s*akq; a[q,k]=s*akp+c*akq
                a[p,p]=app-t*apq; a[q,q]=aqq+t*apq; a[p,q]=0.0; a[q,p]=0.0
                for k in range(n):
                    vkp=V[k,p]; vkq=V[k,q]
                    V[k,p]=c*vkp-s*vkq; V[k,q]=s*vkp+c*vkq
    w=np.diag(a).copy(); idx=np.argsort(w); return w[idx], V[:,idx]

rng=np.random.default_rng(20261012)
def sym(n,dt):
    X=rng.standard_normal((n,n)); return ((X+X.T)/2).astype(dt)

print("=== Jacobi vs LAPACK(numpy) 符号差列数 ===")
for n in (15,16,24,50):
    for t in range(3):
        A64=sym(n,np.float64); A32=sym(n,np.float32)
        # golden = numpy(float64 精度)，注意 numpy 对 f32 也走 float64 内部
        wg,Qg = np.linalg.eigh(A32)          # 平台风格: 输入 f32，numpy 内部 f64
        ref=Qg.astype(np.float64)
        for tag,A in (("jac64",A64),("jac32",A32)):
            w,Q=jacobi(A)
            Qf=Q.astype(np.float64)
            dots=np.array([np.dot(ref[:,j],Qf[:,j]) for j in range(n)])
            neg=int((dots<0).sum())
            mism=float((~np.isclose(Qf,ref,rtol=5e-3,atol=5e-3)).mean())
            print(f" n={n:3d} t={t} {tag}: sign_neg={neg:3d}/{n}  mism@5e-3={mism:.4f}")
