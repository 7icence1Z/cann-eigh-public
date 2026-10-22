# 探索卡 · eigh:vp-608-nlargen-gm

## ① 结构化事实段（探索 agent 写，≤500 字）

```yaml
node_id: eigh:vp-608-nlargen-gm
parent: root
domain: explore
verdict: INCONCLUSIVE（无真机）
结论: 假设被部分否证。(a) N200GM/N200OPT 失败主因不是整段 GM dstedc 调用次数（每 case 仅 2/4 次）也不是逐行 DMA（412→453s 仅 +18%），而是 dstedc 数值链 2.59MB/核 工作集 vs UB 188,416B 与 dlaed4 的 11.2M 次随机 GM 标量；(b) 「UB 全驻 n≤152/153」硬边界实为 n≤151（n=152 超 960B、n=153 超 3,428B）；(c) R=80 分块把 tridiag DMA 60,147→1,482（40.6×，n=256 33.3×）只省 ~20.5s/case，整批预期 405–420s（墙 181–412s）仍超。
本地: 编译 rc=0；仿真 n=200 b=1 seed=5 pr_V=1.0、seed=1 pr_V=0.995075 与 N200OPT 逐位一致 ⇒ 块搬不改数值；UB 179,328B（95.2%）。
证据指针:
  - verimode3/instances/VP-608/result.json
  - fact:auto-W24-VP-608
  - instances/VP-608/evidence/j2-mem-table.md
  - instances/VP-608/evidence/j4-expect-and-falsifiers.md
exit_ref: VP-608
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 存疑 —— 无真机；分块仅省 20.5s/case，AB 全驻边界纠正为 n≤151；下一步：移交 L2 先解 n=256 双守卫（tc2/tc8 现 pr=0）。
```
