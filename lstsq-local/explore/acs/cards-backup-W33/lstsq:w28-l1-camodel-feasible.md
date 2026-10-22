# 探索卡 · w28-l1-camodel-feasible

## ① 结构化事实段（≤500 字）

```yaml
node_id: lstsq:w28-l1-camodel-feasible
parent: shared:tikicpulib-no-perf-or-numerics-gate
domain: explore
verdict: PASS
结论: CANN 9.0.0 自带 dav_3510 camodel（ESL 910B 模拟）；CPU 实例上 LD_LIBRARY_PATH 指向 camodel 后 aclInit/setDevice/createCtx 全 0、RC=0，日志含 "Start simulation with m_socCycle" 与 "Model stopped successfully" ⇒ 无 NPU 可跑设备侧程序（数值/周期第三通道）。
证据指针:
  - verimode3/instances/VP-663/result.json
  - /mnt/workspace/w28/cam.log
exit_ref: VP-663
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— 待接 custom opp（ASCEND_CUSTOM_OPP_PATH=build/tmp/vendors/custom）+ aclnn runner，即可在无 A2 情况下验数值。
```
