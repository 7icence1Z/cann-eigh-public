import numpy as np, scipy.linalg as sla
TOL=1e-4
print("Sturm 路径的 λ 分辨率上限 = 括号宽/2 = w/(n*2^R)/2, w=Gershgorin 宽度~2||A||")
print("题面容差：|dl| <= 1e-4(1+|l|)  => 对 |l|~0 就是 1e-4 绝对")
print()
for n in (50,64):
    R=16
    print(f"--- n={n} ---")
    for s in (1,2,3,5,10,20,30,50,100):
        rng=np.random.default_rng(11)
        M=rng.standard_normal((n,n)); A=((M+M.T)/2.0*s).astype(np.float32)
        lamr=sla.eigh(A.astype(np.float64),driver="evd")[0]
        # 纯 Sturm 分辨率模型：λ 误差 ~ 括号宽/2
        w=float(np.abs(A).sum(axis=1).max())*0  # 不算 Gersh, 直接用谱宽近似
        w=float(lamr[-1]-lamr[0])
        pred=w/(n*2**R)/2      # 预测的绝对 λ 误差
        print(f"  s={s:4d} ||A||max={np.abs(A).max():8.2f} 谱宽w={w:8.3g}  预测|dl|={pred:9.3g}  容差比={pred/TOL*(1)/(1):6.2f}")
