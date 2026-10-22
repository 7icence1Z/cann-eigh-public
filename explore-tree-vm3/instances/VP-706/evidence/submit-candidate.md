# submit-candidate VP-706

- variant: `W34-VP-706-gate-window-1e6`
- code: `/home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code`
- verdict: PASS
- 4 文件 md5（提交前核对，防版本漂移）:
```
eb40d9bb4a59  op_host/linalg_lstsq.cpp
2b7aa1b65c87  op_kernel/linalg_lstsq.cpp
1321bcab9692  op_kernel/linalg_lstsq_tiling.h
83c940bbd083  op_kernel/tiling_key_linalg_lstsq.h
```
- 已核判据：diff 单变量 / 本地两 shape PASS / compliance 0 / REAL_RC=0
- 真机读数由 worker 唯一写者回填，本文件只声明「这是本 VP 的候选变体」。
