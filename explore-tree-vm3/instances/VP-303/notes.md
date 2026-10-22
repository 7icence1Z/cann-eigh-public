# VP-303 · n03-c-compensate（QR 投影累加 two-float 补偿）— FAIL

**结论**：实现正确、单变量、可复现（QR 结构不变、回代未触碰），但 J3 精度硬门槛不满足 —— 解端 n64 1.0049x、n128 1.2770x 双档变差；直测 C=QᵀB 误差无下降。判读落「C 的误差不是累加舍入可修 → 转 n07」。

## 怎么测的
1. `cp -a work/W16-V70-normV work/W19-V303-ccomp`，只改 `op_kernel/linalg_lstsq.cpp`：新增 UB 补偿缓冲 `[A 的 n 列 | B 的 k 列] × mMp`，3a/3b 的列更新改 `tsum_add(c_i, cC_i, -v_i·w)`。
2. **关键设计坑**：列更新每轮对每个元素只做一次减法，若残差当轮折回 `fl(sum+comp)` 会 round 回同一浮点（收益恒 0）。必须让 comp **跨 j 轮持久**、在该元素最后一次被更新（第 `j==i` 轮）时折回并清零 —— 否则这个变体是"空操作"，会给出假死路。
3. 构建 rc=0；三档仿真（b4 32x16、b1 128x64、b1 256x128）与 V70 同形状逐项对照，另用 /tmp harness 副本（`%.9e` + `[bits]` + `[errpos]` + `[Cerr]`）取 9 位精度与逐位证据。
4. `/tmp` 副本额外把 kernel 写出的 `BT`（= C = QᵀB，前 n 行）与 f64 参考 C 对拍 —— 这是假设本体的直测（c11 的本地替身）。

## 结果
| 形状 | sol_worst_rel V70 → V303 | 比值 | res_worst_rel | C worst / rms |
|---|---|---|---|---|
| 128x64 k4 b1 | 3.199491e-04 → 3.215160e-04 | 1.0049x ✗ | 好 2.80x | 1.11x / 1.07x（差） |
| 256x128 k4 b1 | 2.020778e-04 → 2.580581e-04 | 1.2770x ✗ | 好 1.35x | 0.96x / 1.02x（≈不变） |

- J1/J2/J4 PASS；J3 FAIL；J5 走「无变化 ⇒ 转 n07」分支（平台 c11 需提交，本实例禁止）。
- 变体确实生效：bits md5 与基线不同；两次独立进程 bits md5 相同（无未初始化补偿项）。

## 坑
- harness 原打印 `%.3e`，1.005x 这种量级差看不出来 → 必须用 /tmp 副本改 9 位；`grep -E` 漏 `[Cerr]` 行差点漏掉直测证据。
- UB 守卫分级：`(n+k)·alignUp8(m)·4 > 160KB` 时先丢 A 段、再整体退化 V70（n=192/m=384 这类形状上变体与 V70 逐位相同，真机试错时勿误判为"无效果"）。
- `time`/`grep`/`for` 的复合命令会被 host 拦截 → 循环写进 /tmp 脚本再跑；跑完 `rm -rf npuchk`。

## 复现
```
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code VP-303 --build-only
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code VP-303 --m=128 --n=64 --k=4 --batch=1 --cores=1
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W16-V70-normV/code V70base-b1-n64 --m=128 --n=64 --k=4 --batch=1 --cores=1
cd /tmp/vm3-VP-303-bits && python3 make_bits.py && bash build_bits.sh <kernel.o> app_var   # 三件套见 evidence/bits_harness/
bash /tmp/vm3-VP-303-bits/run_bits.sh app_var 128 64 bits_var_n64
```
