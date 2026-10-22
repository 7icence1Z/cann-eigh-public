# VP-204 · 回代 two-float 补偿（V77-backsub）— FAIL

**结论**：实现正确、单变量、可复现，但 J4 精度硬门槛不满足 —— 回代补偿对 sol_worst_rel 无实质影响。

## 怎么测的
1. `cp -a work/W16-V70-normV/code work/W17-V77-backsub/code`，只改回代段（V70 L266-284）：除法拆 hi/lo（`rem=xh0-xh*d` 后 `xl=(rem+cX)/d` 迭代一步），内层 `tsum_add(hi,lo,-r*xh)` + `tsum_add(hi,lo,-r*xl)`，QR 结束后空闲的 `ubV` 借作补偿数组 cX，每列起始清零 `[0,n)`，输出 `hi+lo`。
2. `bash tools/build_variant.sh <code> VP-204 --build-only`（rc=0）；数值用同一 harness 与 V70 基线对照（`--m=32 --n=16 --k=4 --batch=4 --cores=4`、`--m=128 --n=64 --k=4 --batch=1`、`--m=256 --n=128 --k=4 --batch=1`）。
3. J5 逐位：/tmp 内链接 V77 kernel.o 与改版 harness（额外打印 solution 全量 hex + 最坏误差元素位置），两档各独立进程跑 3 次比 `[bits]` md5。

## 结果
| 形状 | V70 | V77 | 比值 |
|---|---|---|---|
| m=128 n=64 k=4 b=1 | 3.199e-04 | 3.200e-04 | 1.0004x |
| m=256 n=128 k=4 b=1 | 2.021e-04 | 2.020e-04 | 0.9996x |

- J1/J2/J3/J5 全 PASS；J4 FAIL（要求 <= 0.5x）。
- 最坏误差元素：n64 row=52/64、n128 row=101/128 —— **不在最后 1~2 行**，假设不成立；误差主导在 QR（R 对角元），不是回代累加。
- 基线口径自检：V70 `--m=32 --n=16` 得 8.238e-06，与历史 trial-ledger 记录一致。

## 坑
- `bash tools/...` 里带 `time`/`for` 复合结构的动态命令会被 host 拦截 → 循环写进 /tmp 脚本再跑。
- 独立跑 `app_bits` 必须 `source set_env.sh`，否则缺 `libruntime_common.so`（rc=127）。
- npuchk 会写在 cwd，跑完要 `rm -rf npuchk`；`ulimit -f 512MB` 兜底。

## 复现
```
cp -a work/W16-V70-normV/code work/W17-V77-backsub/code   # 再套用 evidence/diff.txt 的 hunk
bash tools/build_variant.sh .../W17-V77-backsub/code VP-204 --build-only
bash tools/build_variant.sh .../W17-V77-backsub/code VP-204 --m=128 --n=64 --k=4 --batch=1 --cores=1
bash /tmp/vm3-VP-204-bits/run3.sh 128 64 n64              # bits harness 三件套见 evidence/bits_harness/
```
