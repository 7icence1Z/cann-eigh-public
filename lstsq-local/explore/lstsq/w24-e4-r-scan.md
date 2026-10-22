# 探索卡 · eigh:w24-e4-r-scan

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: eigh:w24-e4-r-scan
parent: root
domain: explore
verdict: PASS（J1-J4 判据闭合）/ 主假设预期否证
结论: 基线 kernel 无 const uint32_t R（grep=0）；转置块实体是 M1DBacktransformGm 列块宽魔数 16（L2487 调用实参、L2852 bktFloats 乘数），已提升为单一 const R 并留 diff。
编译: r4/r16/r32 三次 rc=0，warning 19 条与基线集合完全相同。
UB: n=200 峰值 40128/59328/84928B（R=32 余量 56.8%），悬崖 R>96（EIGH_UB_USABLE 188416）。
DMA: n+ceil(n/R)(n-2)=10100/2774/1586；R16→R32 仅省 1.90MB（≤11.9ms）= 实测 75s 的 0.016% ≪ 判读阈值 750ms ⇒ 「time 主因=转置块 DMA 次数」否证。
旁证: n=256,b=4 被 if(n>200)return(L2860) + ubFloats 守卫(L2855, 271424B) 双重 return，实测 95us/pr=0。
证据指针:
  - verimode3/instances/VP-609/result.json
  - fact:auto-W24-VP-609
  - instances/VP-609/evidence/j2-j3-ub-dma-calc.txt
  - instances/VP-609/evidence/j4-expected-time-table.txt
exit_ref: VP-609
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信 —— 无 const R（两处魔数 16），DMA 收益 ≤0.016% ≪ 1% 阈值；下一步：省下 3 发，转 TransposeGm 行块化。
```
