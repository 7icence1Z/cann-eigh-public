# VP-02 记录
- 只读运行 `python3 instances/VP-02/evidence/collect_models.py`：7789 返回37个、8080返回13个模型ID，均HTTP 200。
- `python3 instances/VP-02/evidence/build_candidate_mapping.py` 生成50条endpoint+model候选映射，覆盖本次目录全部条目；唯一ID共49个。
- 映射将两个endpoint暂列为 `unverified-endpoint-7789` 与 `unverified-endpoint-8080` 候选组；各含37/13项，均>=8，候选 `max_inflight: 1`。
- API目录不暴露可审计的provider账号归属，候选endpoint组不可声称等于独立账号数。
- 未运行指定 `vp02_group_cap.py`：脚本会写共享 `gate/channels.yaml`，超出任务书允许写入范围；无交互批准时采取安全默认。
- 因此未取得三组双并发的HTTP code、429及 `rollback_ok` 证据；无真实容量判断，结果为 `INCONCLUSIVE`。
- 复现只读采集：`python3 /home/wzh/go/verimode3/instances/VP-02/evidence/collect_models.py`；生成映射：`python3 /home/wzh/go/verimode3/instances/VP-02/evidence/build_candidate_mapping.py`。
