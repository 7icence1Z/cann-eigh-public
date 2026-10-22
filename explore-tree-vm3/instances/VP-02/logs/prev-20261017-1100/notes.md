只读调用两个本机 `/v1/models` endpoint：7789 返回 37 个、8080 返回 13 个模型 ID；原始响应已保存为 `evidence/model-discovery.json`。
据 endpoint 暂拟 50 行 `same_source_group` 表，见 `evidence/proposed-same-source-groups.yaml`；这只是候选映射，不证明上游账号同源。
配置 `gate/channels.yaml` 目前只有 9 个 channel、8 个不同模型 ID、4 个配置组，各组 cap 均为 1；与 API 全量目录不一致。
并发探测通过 `gate/lease.py chat` 启动三组各两个客户端，共 6/6 成功、HTTP 200、429=0；组内 cap=1 会先排队，故不等同真实上游 2 并发测试。
账号归属、独立 provider 账号数，以及“组数等于独立账号数”仍无可审计证据，结论 INCONCLUSIVE。
复现：`python3 /tmp/vm3-VP-02-model-discovery.py`；`python3 /tmp/vm3-VP-02-map.py`；`python3 /tmp/vm3-VP-02-lease-probe.py`。
以上请求未绕过中央租约；没有修改 `gate/channels.yaml`，没有调用提交接口。
