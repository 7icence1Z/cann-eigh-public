# 探索卡 · eigh:w25-e11-transpose-tile

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: eigh:w25-e11-transpose-tile
parent: eigh:w24-e4-r-scan
domain: explore
verdict: FAIL
结论: TransposeGm(submit/code L2521)=4n² 次 GM 标量(n=200:160000)，改行块 DataCopyPad(CB=8：ZB 行 8n B→UB、UB 内转置、ZBT 行 64 B 写回；diff 70 行；对齐/编译 OK；n=200 dump 字节一致)。收益否证：n=200 单 case 75 s 下按 9.4 us/次上界仅 1.50 s=2.0%≪8%，达 8% 需 37.5 us/次，不可能 ⇒ dead_end。基底 safe128 无 TransposeGm(>128 return)，n=256 L2860 return，n=200 才执行。
证据指针:
  - instances/VP-616/evidence/j1_transpose_locate.txt
  - instances/VP-616/evidence/j2_diff.patch
  - instances/VP-616/evidence/j2_align_check.txt
  - instances/VP-616/evidence/j2_build.log
exit_ref: VP-616
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 驳回（info_gain=mid）—— 关闭 TransposeGm 线：收益上限 2.0% ≪ 8%，且 safe128 基底无该函数
```
