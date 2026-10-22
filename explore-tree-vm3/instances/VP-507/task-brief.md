# verimode3 实例任务书 · VP-507

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是产出并本地验证 V251 变体。不得处理其它实例的验证点。

## 一、验证点

- **ID**：VP-507
- **波次**：W23（主控层追加节点）
- **标题**：g07-colff · A 列更新的 two-float 补偿（列均衡 + 不置 0）
- **待验证假设**：VP-502 已证明 nk-1 误差 96.0% 来自 C 分子、而 C 误差继承自 f32 反射器（A 列更新）路径；把这**一条路径**改为 two-float 补偿（f64 累加效果、f32 存储），可让 |dx[nk-1]| 从 ~4.07e-4 降到 ~1e-5，使绝对容差 1e-4 内通过，且不破坏其它元素。
- **前置依赖**：VP-502（误差分解）、W20-V228（列均衡基线）

## 二、完成判据（硬门槛）

**只有 `/home/wzh/go/verimode3/instances/VP-507/result.json` 存在且是合法 JSON，本实例才算完成。**

判据：
```
J1 底 = /home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code（kernel md5 9bc6c9bbe9a8c5cebe7b99206bc5a031）。
   先去掉 V228 的「把 ubSol[nk-1] 置 0」那一行，恢复原值；diff 只命中该 1 行。
J2 在 kernel 的 QR 3a 段（A 右侧列更新；当前行号约 L216-237，`ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);`）
   加入 two-float 补偿：对每个 i，p = v_i*w 用 Dekker two-product（split=4097）得 (p_hi,p_lo)，
   再 c_i_new = (c_i - p_hi) - p_lo（two-sum 简化）。只改 3a（A 列），不动 3b（B 列）。
   额外 f32 缓冲：再申请一个 ubCLo（m floats），或按 8 行块复用——注意 UB 预算（R=8 时总计约 60KB，上限 192KB）。
J3 编译 rc=0（bash /home/wzh/go/verimode3/tools/build_variant.sh <你的 code> VP-507 --build-only），
   并跑仿真 m=128 n=64 k=4 batch=1 与 m=192 n=96 k=4 batch=1（--cores=1）。
J4 与 V228 对照（用相同 shape 的 dump 逐元素比对）：
   - 除 nk-1 外元素误差不得变大（逐位相同或更小）；
   - nk-1 的 err/lim（margin）必须下降；报告两个 shape 的 margin 前后值。
J5 若 two-float 方案在 AscendC 上编译失败或数值变差，立即写死因 + 保留最小可编译版本，verdict=FAIL（不许猜 PASS）。
J1-J5 → PASS。node_id=g07-colff。
```

判定规则：全部判据满足才是 PASS；证据不足写 INCONCLUSIVE。

## 三、执行入口

```
底目录：/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code
新建：/home/wzh/go/cannjudge/lstsq/work/W23-V507-colff/code（完整 4 文件：op_host/linalg_lstsq.cpp、
      op_kernel/linalg_lstsq.cpp、op_kernel/linalg_lstsq_tiling.h、op_kernel/tiling_key_linalg_lstsq.h）
编译：bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V507-colff/code VP-507 --build-only
仿真：bash /home/wzh/go/verimode3/tools/build_variant.sh .../W23-V507-colff/code VP-507 --m=128 --n=64 --k=4 --batch=1 --cores=1
参考：/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp（md5 ef23678c，只读；V228 由它演化）
```

## 四、工作纪律

1. **不提交平台**；不调用 shared_submit / cdp_submit / submit_gate / enqueue / worker。
2. 只写自己的实例目录、/tmp/vm3-VP-507-*、以及 work/W23-V507-colff/；不改 submit/code 与其它 work/。
3. 每完成一条判据先落一次 result.json（防 NO_RESULT）。
4. 不要用 fleet / 内置 subagent；不要输出伪工具调用。
5. 预算约 40 分钟；阻塞点先写 INCONCLUSIVE + 剩余待办。

## 五、产物

1. `instances/VP-507/result.json`（PASS|FAIL|INCONCLUSIVE + evidence 数组 + notes）
2. `instances/VP-507/evidence/`（diff.patch、build.log、sim 日志、margin 对照表）
3. `instances/VP-507/notes.md`（3~10 行：改法、坑、复现命令）

## 六、关键背景（避免重复死路）

- 已排除：C 的 two-float 补偿（VP-303）、MGS2、pivoting、除法 two-float（V216 逐位不变）、clamp、迭代精化、重正交、写回路径。
- 真机事实：把 solution[nk-1] 置 0 后，8 个 case = total-1（除它之外全对）；c2 列均衡后 3042/3072；c11 2399/2400。
- 目标不是"更精确"本身，而是让 nk-1 的绝对误差 < 1e-4 + 1e-4*|golden|（|x| 可能只有 0.07，容差 ≈1.07e-4）。
