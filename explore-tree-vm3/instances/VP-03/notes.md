# VP-03 实测记录
- 执行命令：`cd /home/wzh/go/verimode3 && python3 tools/vp/vp03_lease60.py --total 60 --concurrency 60 --out /tmp/vm3-VP-03/loadtest-60.json`
- 使用 60 个线程，经 `gate.lease.chat` 请求 stable 通道；每个请求结果和 `wait_s` 均记录在 `evidence/loadtest-60.json`。
- 结果：60/60 最终成功，429=0，503=0；排队取租约 p95=682.973s，超过 300s 门槛，故总体 FAIL。
- `gate/channels.yaml` 没有 `weight` 字段；按入口实现等权轮转，未做加权分发。
- 复核命令：`cd /home/wzh/go/verimode3 && python3 gate/lease.py stats`；测试后 inflight 为空，硬上限/动态上限均为 20。
- 注意：stats ledger 是累积数据，不能单独作为本轮计数；本轮逐请求证据以 `evidence/loadtest-60.json` 为准。
