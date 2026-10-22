# verimode3 实例任务书 · VP-511

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是判定平台 golden 是否为 f32 SVD（gelss/gelsd/sgesdd/Jacobi），并给出实现路线。

## 一、验证点
- **ID**：VP-511 · 节点 `g11-svd-hypothesis`
- **动机（主控真机事实）**：
  - V228（f32 QR + 列均衡 + 置 nk-1=0）是当前最优：8 个 case 只剩 1 个元素不匹配（total-1），c2 差 30/3072，c11 差 1/2400。
  - V508（全链 two-float）真机反而让**所有非 nk-1 元素变差**（c0 60/64、c2 2304/3072）⇒ 平台 golden 不是 f64。
  - VP-510 证明「朴素 LAPACK sgels 顺序」比当前补偿版更差 ⇒ golden 不是 f32 sgels 的朴素顺序。
- **假设**：平台 golden = **f32 SVD 路径**（numpy/scipy 默认 lstsq 用 gelsd；SVD 与 QR 的差异集中在病态方向 = 最后一个解分量 nk-1，与平台签名一致）。

## 二、判据
```
J1 用 scipy.linalg.lapack 的 f32 SVD 路径生成 golden 候选：
   G_svd  = sgesdd（divide&conquer SVD）
   G_svd2 = sgelsd（SVD 最小二乘）
   G_jac  = 自写 f32 单边 Jacobi SVD（numpy float32 实现）
   并保留 G_qr = f32 QR（当前 kernel 顺序 K0，复用 VP-502/510 代码）。
J2 在 6 组 shape（total=64/512/3072/45/300/2400）× cond ∈ {10,30,100,300,1e3} × 3 seed 上，
   计算 G_qr 与各 SVD 候选的逐元素失配数（容差 1e-4+1e-4|g|）与失配下标分布（是否集中在 nk-1 / 末行）。
J3 关键判定：是否存在一个 SVD 候选，使「G_qr vs 该候选」的失配数 ≈ 平台签名
   （多数 shape 失配=1 且下标为 nk-1；3072 的 shape 失配 30 左右）？
   若有 → 假设成立（给出候选与 cond 区间）；若所有 SVD 候选的失配都远大于平台签名 → 假设否证。
J4 若假设成立：给出 kernel 实现 Jacobi 单边 SVD 的复杂度/内存/精度评估（m,n<=512，batch<=32，f32），
   以及「只对最后一个 RHS 列做 SVD 精算、其余用 QR」的混合路线是否可行（Pass 优先）。
J5 若假设否证：给出剩余候选（f32 QR with pivoting / f32 QR + 迭代精化 / f32 正规方程）的下一步判定清单，
   并说明为什么平台签名（只有 nk-1 错）在其他算法下无法解释。
J1-J5 → PASS。node_id=g11-svd-hypothesis。
```

## 三、执行入口
```
Python: /home/wzh/go/venv-w23/bin/python（numpy/scipy）
复用：verimode3/instances/VP-510/evidence/{compare_sgels.cpp,gen_golden.py,cases_cond1e3.txt}
     verimode3/instances/VP-502/evidence/sim_qr.cpp（K0）
只写：instances/VP-511/、/tmp/vm3-VP-511-*
```

## 四、纪律
1. 不提交平台、不改 submit/code。
2. 每完成一条判据先落 result.json。
3. 预算 40 分钟。允许写脚本到 /tmp；结论必须带数字。

## 五、产物
instances/VP-511/result.json + evidence/（match 表、下标分布、SVD 候选对比）+ notes.md。
