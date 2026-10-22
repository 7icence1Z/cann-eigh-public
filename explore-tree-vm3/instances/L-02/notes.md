# L-02 · solution 输出长度与 pad（W6 / lstsq 507035）

## 怎么测的
1. 复制 `submit`+`local` 到 `/tmp/vm3-L-02/lstsq`（不动主工作区）；原仓 kernel sha256=`9670b2b8…f5029214`，与 L-06 记录一致。
2. 判据 1：`python3 evidence/nk_mod8.py` 算 8 组 (n,k) 的 `n*k%8`，只有 (1,1) 非 0；任务书给的 (16,4)/(48,1) 分别是 64/48，均不触发。
3. 判据 2：读 SDK —— `DataCopyExtParams.blockLen` 单位是字节（`kernel_struct_data_copy.h:206`）；`DataCopyPadUB2GMImpl` 只断言 UB 侧地址 32B、padding 参数固定传 0、没有 `blockLen%32` 检查（`kernel_operator_data_copy_impl.h:544-570`）；反汇编 `DataCopyAlignCompute` 可见 blockLen 以 21-bit 字节字段编码（`and $0x1fffff`）。另写 canary 程序实测 UB→GM 的 `DataCopyPad`：blockLen=4/16/32/40B 时 GM 改写字节数为 4/16/32/40，overhead 恒 0。
4. 判据 3：按任务书实现 `cpS=alignUp8(n*k)*4` + UB pad 区补零（`evidence/03-fix.diff`），跑 (1,1)、(4,3,1)、(32,16,4)、(96,48,1)。

## 坑
- 修法在 n*k 非 8 倍数时向 GM 多写 28B（(1,1)）/20B（(4,3,1)）→ CPU 仿真直接 SIGSEGV（栈 `copy_ubuf_to_gm_align_b32 → PV_MEM::write → memcpy_s`），solution 读回全 0；把 harness 的 sGM 多分配 64B 后同一修法才 PASS ⇒ 越界字节与崩溃因果闭合。
- 任务书两形状 (16,4)/(48,1) 的 n*k 都是 8 的倍数，`solLenPad==solLen`，修法等价于没改，不能证明任何 pad 修复。
- CPU 仿真是功能仿真，不校验真机 GM 物理边界，也不能证明 507035 根因；但足以否证“当前长度会截断/越界”和“alignUp8 是安全修法”。

## 结论
假设否证：`mN*mK*4` 是精确字节数，不需要 alignUp8，当前尾部越界 0 字节、不截断（基线 (1,1) `sol_worst_rel=0`、(4,3,1) `1.64e-07`，均 PASS）。判据 3 的给定修法在单位矩阵 case 实测 FAIL(SIGSEGV)，三条判据未全满足 ⇒ `verdict=FAIL`。

## 复现
```bash
S=/tmp/vm3-L-02/lstsq; rm -rf /tmp/vm3-L-02; mkdir -p $S
cp -r /home/wzh/go/cannjudge/lstsq/submit /home/wzh/go/cannjudge/lstsq/local $S/
python3 evidence/nk_mod8.py                                    # 判据 1
bash /tmp/vm3-L-02/canary/build_canary.sh                      # 判据 2 canary
# 应用 evidence/03-fix.diff 到 $S/submit 后：
cd $S && LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-02/build-fix bash local/cpu_sim/build_and_run_lstsq.sh --m=1 --n=1 --k=1
cd $S && LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-02/build-fix bash local/cpu_sim/build_and_run_lstsq.sh --m=32 --n=16 --k=4
cd $S && LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-02/build-fix bash local/cpu_sim/build_and_run_lstsq.sh --m=96 --n=48 --k=1
```
