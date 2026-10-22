# 探索卡 · w28-l2-camodel-910b-unsupported

## ① 结构化事实段（≤500 字）

```yaml
node_id: lstsq:w28-l2-camodel-910b-unsupported
parent: lstsq:w28-l1-camodel-feasible
domain: explore
verdict: FAIL
结论: CANN 9.0.0 的 camodel 覆盖实测：dav_3510（950PR）可启动（aclInit=0/setDevice=0/createCtx=0，soc=Ascend950PR_9589）；目标 910B3 的 dav_2201 不可用（aclInit=500000、setDevice=107001）；在 dav_3510 下跑 ascend910b 自定义算子会在 setDevice 报 507033。⇒ camodel 不能替代 A2 验证 910B3 数值。aclnn runner 本身已编译通过（-lcust_opapi -lnnopbase -lascendcl），资产保留。
证据指针:
  - verimode3/instances/VP-664/result.json
  - /mnt/workspace/w28/aclnn_2201.log
  - /mnt/workspace/w28/aclnn_final.log
exit_ref: VP-664
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— 负面结论：camodel 只有 950PR 模型，不能替代 A2；下次别重走。
```
