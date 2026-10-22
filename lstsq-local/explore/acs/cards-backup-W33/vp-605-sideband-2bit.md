# 探索卡 · lstsq:vp-605-sideband-2bit

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:vp-605-sideband-2bit
parent: n-observability
domain: explore
verdict: INCONCLUSIVE
结论: 2-bit 线性 time 编码探针 P1（尾数 bit22/bit21）/P2（exp 127/128/129）已就绪：档间 145.6us、SNR 18.0x（8.07us 波动），最长档 645.16us < 已正常判分上限 1.295s（W13-V95）；J1/J3/J4 闭合。
未闭合: J2 —— base/P1 编译 rc=0 且本地 PASS，P2 编译运行中；三份 dump bit 级对拍未做。进程无 .exit，result.json 为进行中态（1747B）。
设计: 只读 ubX[mN-1] 后对已用完 AT 区做 DMA 循环，不写 solution/residuals；iters=code*40000。
证据指针:
  - verimode3/instances/VP-605/result.json
  - fact:auto-W24-VP-605
  - instances/VP-605/evidence/reading.md
  - instances/VP-605/evidence/time_budget.md
exit_ref: VP-605
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑 —— J1/J3/J4 就绪但 J2 未闭合、零真机数据（无 .exit）；下一步：补 P2 编译+dump 对拍后再评估，暂不占真机额度。
```
