# 探索卡 · lstsq:w24-l4-rtile-scan

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: lstsq:w24-l4-rtile-scan
parent: root
domain: explore
verdict: PASS（J1-J4 判据闭合）
结论: V228 的 R（tile 行数==R 未分离）只有两处常量：L57 控 UB、L114 控 3 处转置循环步长。R=4/16/32 编译 rc=0，solution 与 V228 逐字节差异=0（sha256 同、residuals 同、含尾部块 Re<R）。
UB: 6656/7680/11776/19968B ≪ TOTAL_UB_SIZE 196608B ⇒ R=32 不禁发。
DMA: 每 batch(m=128) 4448/2224/1112/556 次 ⇒ R=16=0.50x、R=32=0.25x。
预期: R=16 −10~−25%、R=32 −15~−37.5%（f=DMA 段占比未标定）；R=4 负收益且写回 i0 为 16B 非 32B 对齐（507035 风险）。
证据指针:
  - verimode3/instances/VP-604/result.json
  - fact:auto-W24-VP-604
  - instances/VP-604/evidence/J4-ub-and-dma.md
  - instances/VP-604/evidence/J3-bitcompare.txt
exit_ref: VP-604
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑 —— R 四档 bit 等价、DMA 4448→556、UB 19.9KB 远低限，10–30% 未测；下一步：只发 R=16 与 V603 合并，弃 R=4。
```
