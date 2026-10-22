# verimode3 实例任务书 · VP-512

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**：审计 lstsq kernel 的 DMA/同步边，判定是否存在可解释 `solution[n*k-1]` 异常的竞态，并产出修复变体。

## 一、背景（真机事实）
- 平台 pr：V228（f32 列均衡 + 置 nk-1=0）= 8 个 case 只差 `solution[n*k-1]` 一个元素；c2 3042/3072；c11 2399/2400；c0 已 Pass。
- nk-1 的**原值**会触发「整 case 判 0」；0 / 2×原值 / 0.5×原值可解除；±1e-4 与 two-float 值不解除（多数 case）。
- 已排除：精度类（two-float/朴素序/SVD）、值缩放、-0.0、写回路径（只-touch 与真写回逐位相同）。
- **未排除**：DMA/事件同步缺陷（尤其写回与 residuals 之间、ubSol 的读、ubC/ubV 的跨阶段复用）。共享账号 pass 案例 safetybelt 的经验：「显式 V→MTE3 完成边（不依赖编译器自动插入）——潜在竞态可解释偶发 WA」。

## 二、判据
```
J1 静态审计：列出 kernel 全部 SetFlag/WaitFlag 对（事件 ID、pipe、位置行号），画出 DMA/计算流水：
   转置 A→AT（L125-160）、转置 B→BT（L162-200）、QR 3a/3b（L216-255）、对角写（L256-262）、
   回代（L263-285）、solution 写回（L540-566）、residuals（L567-640）。
J2 重点判定 4 个高风险点：
   a) solution 写回（S_MTE3 → DataCopyPad → MTE3_S）与紧接着的 residuals 读 mWs 是否可能重叠；
   b) residuals 循环里 ubSol.GetValue（S 单元）与 mResGm 的 MTE3 写是否共享事件导致误放行；
   c) ubC/ubV 在 QR 3a/3b 与 residuals 之间复用，是否有未等待的 MTE2_S；
   d) 最后一个 batch 的 solBase=b*n*k 写回的 cpS 长度（n*k*4，非 8 对齐）是否触发 DataCopyPad 的对齐退化。
   对每点给「有竞态/无竞态/需实验」判定 + 依据（代码行 + 语义）。
J3 若判定有竞态：产出变体（补显式边：如写回后追加 MTE3_S 等待、residuals 前加 S_MTE2 屏障、
   或把 ubSol 读改为独立缓冲），并本地 dump 逐位对照证明「除 nk-1 外与 V228 一致」。
J4 若判定无竞态：写死因（为什么 nk-1 不可能由同步导致），并列出剩余可解释项（如 DataCopyPad 对齐、UB 越界、tiling 参数）。
J5 无论结论，产出一份「6 条同步边清单」对照 safetybelt 的做法（哪些已满足、哪些缺失、哪些不适用）。
J1-J5 → PASS。node_id=g12-sync-audit。
```

## 三、执行入口
```
kernel：/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp
编译：bash /home/wzh/go/verimode3/tools/build_variant.sh <变体code> VP-512 --build-only
仿真：bash /home/wzh/go/verimode3/tools/build_variant.sh <变体code> VP-512 --m=128 --n=64 --k=4 --batch=1 --cores=1
dump 对照：复用 /home/wzh/go/verimode3/instances/VP-507/evidence/patch_cpu_sim_dump.py（只改 /tmp 副本）
只写：instances/VP-512/、/tmp/vm3-VP-512-*、work/W23-V512-sync*/（新目录）
```

## 四、纪律
1. 不提交平台；不改 submit/code 与其它 work/。
2. 每完成一条判据先落 result.json。
3. 预算 35 分钟。

## 五、产物
instances/VP-512/result.json + evidence/（同步矩阵、diff、dump 对照）+ notes.md
