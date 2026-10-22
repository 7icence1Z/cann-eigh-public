# VP-303 · n03-c-compensate 证据汇总

被测变体：`/home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code`（底：`work/W16-V70-normV/code`）
测量环境：CPU 仿真 harness `local/cpu_sim/build_and_run_lstsq.sh`，cond=1e2，seed=20261017，mode=aiv。
全部数值为 harness 打印的 `sol_worst_rel` / `res_worst_rel`（`instances/VP-303/evidence/*.log`），
C 端指标 `[Cerr]` 来自 /tmp 的 harness 副本（额外把 kernel 写出的 BT = C = QᵀB 与 f64 参考 C 对拍）。

## 表 1 · 判据形状（batch=1，cores=1）

| 形状 | 指标 | V303-ccomp | V70 基线 | 比值 |
|---|---|---|---|---|
| m=128 n=64 k=4 | sol_worst_rel | 3.215160303e-04 | 3.199490856e-04 | **1.0049x（变差）** |
| m=128 n=64 k=4 | res_worst_rel | 3.728969243e-08 | 1.043648142e-07 | 0.3573x（好 2.80x） |
| m=256 n=128 k=4 | sol_worst_rel | 2.580581235e-04 | 2.020778303e-04 | **1.2770x（变差）** |
| m=256 n=128 k=4 | res_worst_rel | 8.243550827e-08 | 1.114555837e-07 | 0.7396x（好 1.35x） |

## 表 2 · 直测假设本体：C = QᵀB 的相对误差（f32 kernel vs f64 参考，仅前 n 行）

| 形状 | 指标 | V303-ccomp | V70 基线 | 比值 |
|---|---|---|---|---|
| m=128 n=64 | C worst_rel | 3.925345e-04 | 3.531957e-04 | 1.1114x（变差 11%） |
| m=128 n=64 | C rms_rel | 3.508644e-05 | 3.273742e-05 | 1.0718x（变差 7%） |
| m=256 n=128 | C worst_rel | 2.903064e-04 | 3.025453e-04 | 0.9595x（好 4%） |
| m=256 n=128 | C rms_rel | 1.852478e-05 | 1.816512e-05 | 1.0198x（差 2%） |

→ C 端误差实质不变（±10% 内的随机涨落，两个形状方向相反）；补偿改变的是数值轨迹，不是精度。

## 表 3 · 其它

| 项 | 值 |
|---|---|
| 构建 `--build-only` | rc=0（evidence/build.log） |
| 仿真 `--m=32 --n=16 --k=4 --batch=4 --cores=4` | sol_worst_rel=2.747e-05，bad_sol=0，res_worst_rel=2.012e-07，bad_res=0 → PASS |
| 确定性（n64 两次独立进程） | `[bits]` md5 均 `ce409a66fe753da4b5e14c6ce87ffbb6`（无未初始化补偿项） |
| 变体确实生效 | n64：bits md5 `ce409a66…` ≠ 基线 `7811a167…`；n128：`2198364e…` ≠ 基线 `b5759705…` |

## 逐位/位置证据

- 最坏解元素位置：n64 `row=52 col=1`（两版同位置）；n128 基线 `row=101 col=3`，变体 `row=12 col=2`。
- C 的最坏元素位置与解的最坏元素位置一一对应（n64 `row=52 col=1`；n128 `row=12 col=2`），
  说明解端最坏误差元素由 C（及 R）决定，但 ulp 级改动 C 只做随机游走、不缩小误差。

## 复现

```bash
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code VP-303 --build-only
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code VP-303 --m=32 --n=16 --k=4 --batch=4 --cores=4
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code VP-303 --m=128 --n=64 --k=4 --batch=1 --cores=1
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code VP-303 --m=256 --n=128 --k=4 --batch=1 --cores=1
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W16-V70-normV/code V70base-b1-n64 --m=128 --n=64 --k=4 --batch=1 --cores=1
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W16-V70-normV/code V70base-b1-n128 --m=256 --n=128 --k=4 --batch=1 --cores=1
# 9 位精度 / bits / [Cerr] 副本（/tmp，一次性）：
cd /tmp/vm3-VP-303-bits && python3 make_bits.py && bash build_bits.sh <kernel.o> app_var
bash /tmp/vm3-VP-303-bits/run_bits.sh app_var 128 64 bits_var_n64
bash /tmp/vm3-VP-303-bits/run_bits.sh app_base 128 64 bits_base_n64
```
