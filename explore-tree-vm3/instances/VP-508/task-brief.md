# verimode3 实例任务书 · VP-508

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是产出并本地验证「整链 two-float QR」变体。

## 一、验证点
- **ID**：VP-508 · 节点 `g08-fullff`
- **假设**：VP-502 的 f_Rf64（A 列更新 + 对角 + 回代整条链 f64）能降 nk-1 误差 96.6%；VP-507 证明只补单次乘积无效（跨列 f32 存储反复量化）。本节点用 **two-float 存储 + 全链补偿**（AT 列以 hi/lo 双 f32 表示）在 AscendC f32 上逼近 f64，使 nk-1 相对误差 < 1e-6。
- **底**：`/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code`（kernel md5 9bc6c9bbe9a8c5cebe7b99206bc5a031）。**去掉「置 nk-1=0」那一行**（恢复原值），保留列均衡。

## 二、判据（硬门槛）
```
J1 建 work/W23-V508-fullff/code（完整 4 文件）。diff vs V228 只应包含：删置 0 行 + QR/回代段的 two-float 改造。
J2 two-float 设计（至少覆盖）：
   a) AT 列（A 的变换列）以 hi/lo 双缓冲读写：每次更新 c = (c_hi,c_lo) - (p_hi,p_lo)，用 two-sum 归一化后存回；
   b) 反射器 v 的构造（ss/vtv/alpha/v0）用补偿算法；
   c) 回代 xj = C/R 与 x_i -= R*xj 用 two-float 除法/乘法；
   d) B 列（C 路径）同步用 two-float。
   若 UB 预算超限，可先只对 n<=256 的 shape 启用（S_CODE 或运行期分支），但必须保证 n=64/96/128 三个 shape 走全链。
J3 编译 rc=0；仿真 m=128 n=64 k=4 batch=1 与 m=192 n=96 k=4 batch=1 均 PASS（bad_sol=0）。
J4 与 V228-去置0 对照（dump 逐元素）：nk-1 的 err/lim 必须下降 >= 10x；且**不得有任何非 nk-1 元素从匹配变不匹配**。
J5 若 two-float 全链导致性能/UB 不可行，给出「最小可行子集」并量化其在 J4 上的收益；若仍不满足 J4，verdict=FAIL 并写死因。
J1-J5 → PASS。node_id=g08-fullff。
```

## 三、执行入口
```
底：/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code
新：/home/wzh/go/cannjudge/lstsq/work/W23-V508-fullff/code
编译：bash /home/wzh/go/verimode3/tools/build_variant.sh .../W23-V508-fullff/code VP-508 --build-only
仿真：bash /home/wzh/go/verimode3/tools/build_variant.sh .../W23-V508-fullff/code VP-508 --m=128 --n=64 --k=4 --batch=1 --cores=1
参考：submit/code/op_kernel/linalg_lstsq.cpp（只读）、VP-507 的 evidence（/home/wzh/go/verimode3/instances/VP-507/evidence/）
```

## 四、纪律
1. 不提交平台；不调用 submit/enqueue/worker/shared_*。
2. 只写实例目录、/tmp/vm3-VP-508-*、work/W23-V508-fullff/。
3. 每完成一条判据先落 result.json。
4. 预算 50 分钟；阻塞先写 INCONCLUSIVE + 剩余待办。

## 五、产物
1. instances/VP-508/result.json（PASS|FAIL|INCONCLUSIVE）
2. instances/VP-508/evidence/（diff、build.log、sim 日志、逐元素 margin 表）
3. instances/VP-508/notes.md

## 六、已知死路（勿重复）
C 的 two-float（VP-303）· MGS2 · pivoting · 除法 two-float（V216 逐位不变）· clamp · 迭代精化 · 重正交 · 写回路径 · **单点 A 列乘积补偿（VP-507，已被跨列 f32 量化吃掉）** · 去补偿朴素顺序（VP-503 更差）。
