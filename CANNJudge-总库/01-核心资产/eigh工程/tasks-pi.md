# 任务书 · pi · eigh CPU 参考实现 + 泛化用例集

先完整阅读 `/home/wzh/go/cannjudge/eigh/TASK-BRIEF.md`（共享上下文，含精确接口契约）。

## 你的唯一写区
`/home/wzh/go/cannjudge/eigh/ref/**`（其余目录禁止写）

## 交付物

### 1. `ref/jacobi_ref.py` —— 纯 numpy 的 Jacobi 参考实现（不许调 scipy/numpy 的 eigh）
- 完整实现题面语义：UPLO='L'/'U' 的**单三角补全**、batch 维 `[*, n, n]`、特征值**非降序**、特征向量**按列存**
- two-sided Jacobi：round-robin 配对，旋转参数用稳定式（τ=(a_qq−a_pp)/(2a_pq), t=sign(τ)/(|τ|+√(1+τ²)), c=1/√(1+t²), s=t·c）
- 收敛判据：offdiag 范数 ≤ tol·‖A‖_F，内部 tol 默认 1e-6；max_sweeps 默认 100
- 自检函数：`‖QᵀQ−I‖_F`、`‖A_eff − Q diag(λ) Qᵀ‖_F / ‖A_eff‖_F`、与 `scipy.linalg.eigh`（仅作 golden 对照）的特征值最大误差
- **不要用 float64 冒充**：主路径用 float32（可用 float64 做内部累加的对照开关，验证精度余量）

### 2. `ref/gen_cases.py` —— 泛化用例生成器
覆盖：n=1 / n 奇 / n 偶 / n=512 / n 非 32B 对齐（如 n=33, 100）/ batch=1 / batch=64 / UPLO='L' / UPLO='U' / **未选中三角注入垃圾大值（1e30）** / 特征值近简并（间隔≈1e-4·‖A‖，构造对角+小扰动）
输出 `.npz` 到 `ref/cases/`，并生成 `ref/cases/manifest.json`（含每例的 n/batch/uplo/是否对齐/构造方式）

### 3. `ref/run_check.py` —— 一键跑自检
遍历 cases，跑 jacobi_ref，输出表格：case 名 / n / batch / uplo / 特征值最大误差 / 正交性 / 重构误差 / 耗时 / PASS|FAIL（判据用题面口径 1e-4）

### 4. `ref/README.md` —— 用法 + **实测结果表**
把 run_check.py 的**真实输出**贴进来（不许编造）。附：Jacobi 收敛 sweep 数统计、float32 精度余量结论（内部 tol 取多少能稳过 1e-4）。

## 硬要求
- 环境：系统 `python3`（3.14.4）；缺失 numpy/scipy 就 `pip install --user numpy scipy`（或 /home/wzh/go/python313/bin/python3.13 -m pip install --user）
- **必须实际运行 run_check.py 并把真实输出写入 README**；跑不通就写卡点
- 性能提示：n=512 batch=64 的纯 Python Jacobi 可能非常慢——**必须向量化（numpy 广播）**，若仍慢就在 manifest 里把大用例标 `heavy`，run_check 默认跳过 heavy 并允许 `--full` 全跑
- `ref/README.md` 末尾写 `## 交接说明`（给主 Agent：算法要点 + 可用性 + 下一步如何映射到 Ascend C）
