# 探索卡 · lstsq:w24-l3-vecaxpy

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w24-l3-vecaxpy
parent: root
domain: explore
verdict: PASS（J1-J4 判据闭合）
结论: V240 Axpy 向量化（+ubV[0,j) 清零）移植到 V228：编译 rc=0，solution+residuals dump 与 V228 逐位相同（1040B md5 1db025a3…，另 2 组亦 0），diff 30 行。
对齐: offset=0、512B 通过 CheckTensorAlignment；ubC[1] 负向对照 SIGABRT(addr 4708)。
基线: V228 同参数本地本就 FAIL（bad_sol=1 源自 lastslot 置 nk-1=0，去掉即 PASS），非移植回归。
待测: 本地 wall_ms 反为基线 2 倍（sim 无 MTE 模型）；真机 pr 与 time≥20% 未测。
证据指针:
  - verimode3/instances/VP-603/result.json
  - fact:auto-W24-VP-603
  - instances/VP-603/evidence/07-bitcompare.txt
  - instances/VP-603/evidence/11-align_negative.log
exit_ref: VP-603
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑 —— 与 V228 三 shape 逐位相同（md5 1db025a3…），time 收益未测；下一步：并入 R=16 合并真机单发，pr 变即回退。
```
