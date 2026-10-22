# verimode3 实例任务书 · VP-513

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**：把共享账号 pass 案例（safetybelt）的结构技术移植到 lstsq，产出数值逐位不变的性能变体。

## 一、可复用清单（来自 W21-RESULTS 第六节，safetybelt kernel 403 行）
1. **扁平函数**（无 class/成员；kernel L28–34）→ safetybelt 实测 3454→2190 周期（-36.6%）
2. **静态 Tensor + 单次 InitBuffer**：移除 TPipe/TBuf，`LocalMemAllocator<UB>` 一次分配 + 手补 `InitSocStateImpl()`；合并输入暂存与工作区（省 75–87 指令）
3. **编译期 shape 特化**（S_CODE 1..6 + 通用回退；Host 按 total 选）→ 首个输入 DMA 前 0 次 tiling 读
4. **tile 策略**：大块搬运替代逐列 DataCopyPad（lstsq 每列 2 次 DMA × n，固定开销 ~1075 周期/次）
5. **关键路径隐藏**：tiling 标量 GM 读搬到输入 DMA 之后（lstsq 已满足）

## 二、判据（先做 1+2，3/4 时间允许再做）
```
J1 底 = work/W20-V228-colscale-lastslot/code（kernel md5 9bc6c9bb…）。
J2 实施「扁平函数」：把 class KernelLinalgLstsq 的 SolveOne/Process 改为自由函数 + 显式参数结构体，
   去掉成员变量；保持所有数值语句逐字等价（只改组织方式）。
J3 实施「单次 InitBuffer / 静态 Tensor」：合并 tBuf 集合（tRow/tT/tCol/tC/tV/tX/tSol）为一次分配 + 偏移量，
   或按 safetybelt 的 LocalMemAllocator 路线；保持每个 buffer 的基址/长度语义不变。
J4 编译 rc=0；仿真 m=128 n=64 k=4 batch=1、m=192 n=96 k=4 batch=1 均 PASS（bad_sol=0）。
J5 **数值逐位不变**：用 dump harness（/home/wzh/go/verimode3/instances/VP-507/evidence/patch_cpu_sim_dump.py，
   只改 /tmp 副本）对比变体与 V228：solution 与 residuals 全部元素逐位相同（不是"误差更小"，是 bit 相等）。
   任何一位不同 → FAIL 并定位。
J6 记录 wall_ms 变化（本地 -O0 仅参考）；给出真机预期收益与风险。
J1-J6 → PASS（J3 若 UB 合并有难度，可只做 J2 + 保留 7 个独立 TBuf，但 J5 仍必须满足）。
node_id=g13-flat-port。
```

## 三、执行入口
```
底：/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code
新：/home/wzh/go/cannjudge/lstsq/work/W23-V513-flat/code（完整 4 源 + 2 CMake）
编译：bash /home/wzh/go/verimode3/tools/build_variant.sh .../W23-V513-flat/code VP-513 --build-only
仿真：bash /home/wzh/go/verimode3/tools/build_variant.sh .../W23-V513-flat/code VP-513 --m=128 --n=64 --k=4 --batch=1 --cores=1
```

## 四、纪律
1. 不提交平台；不改 submit/code 与其它 work/。
2. 每完成一条判据先落 result.json。
3. 预算 45 分钟；J2/J3 保守做，**数值不变优先于性能**。

## 五、产物
instances/VP-513/result.json + evidence/（diff、build.log、dump 对照、wall_ms 表）+ notes.md
