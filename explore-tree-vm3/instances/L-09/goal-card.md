# 目标卡 · L-09

- 假设：平台下发非 float32（bf16）而 kernel 按 float 解释，导致长度/对齐错乱
- 判据：

```
1) 从 probe/_probe_6ad33a6a193e507d8ea10577.json 的 files/host_cpp 与 op_host 声明确认 DT_FLOAT
2) 检查 tiling key 只声明 C_DT_FLOAT 时平台是否可能选到其它分支
3) 给出防御性断言（Init 里校验 dtype 无法拿到时说明）

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
