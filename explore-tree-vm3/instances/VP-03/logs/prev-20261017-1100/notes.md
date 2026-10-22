# VP-03 测试记录
- 同步启动 60 个逻辑 agent；每个请求均通过 `gate/lease.py` 的 `lease.chat` 申请中央租约、处理重试并释放。
- `channels.yaml` 无 `weight` 字段，故按 6 个 stable 通道等权轮询；这不是权重分发验证。
- 结果：60/60 完成记录，429=0、503=0、队列 p95=109.531112s（<300s），成功 50/60。
- FAIL 条件：全部请求最终成功不满足；10 个请求落在 gpt-luna，HTTP 400 不支持 `temperature`，非可重试错误。
- 原始逐请求结果：`instances/VP-03/evidence/loadtest-60.json`；配置检查：`instances/VP-03/evidence/config-inspection.txt`。
- 复现：`python3 -m py_compile /tmp/vm3-VP-03-loadtest.py && python3 /tmp/vm3-VP-03-loadtest.py`（需访问当前已配置模型通道）。
- 不改 `lease.py`、`channels.yaml` 或其他实例；未调用任何平台提交接口。
