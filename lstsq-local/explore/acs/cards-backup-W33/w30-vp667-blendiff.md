# 探索卡 · w30-vp667-blendiff

## ① 结构化事实段（≤500 字）

```yaml
node_id: w30-vp667-blendiff
parent: lstsq:w30-v707-tau-latest
domain: explore
verdict: CONFIRMED
结论: golden 的精确数值取决于 BLAS 后端，而三套实现互不一致（n=256）：ours-vs-scipy(OpenBLAS)=7、ours-vs-torch(MKL)=9、torch-vs-scipy=9。torch 2.11.0+cpu 与 2.14.1+cpu 的 gels 输出**逐位相同**（0/1/9/15）⇒ torch 版本枚举无收益。关键定位：用 LAPACK 的 R 与 Q^T B，我们的逐列回代与 strtrs **逐位一致**（viol=0）⇒ 差异不在回代而在 QR；sgels 返回的 R 与单独 sgeqrf 的 R 有 **94% 元素不同（1 ulp，对角最大差 3.7e-8）**。bad 元素的 diff/tol 多在 1.00–2.0（只超 0.2%~2%）。平台 /api/judge-machines 需 admin，公开面无 torch 版本。
证据指针:
  - /tmp/w29/align/vs_torch.py
  - /tmp/w29/align/isolate3.py
  - /tmp/w29/align/ENUM_FINAL.md
exit_ref: VP-667
side_effects: []
```

## ② 裁决摘要段（指挥官 A 写，≤100 字）

```
[S1.5 裁决] 采信（info_gain=high）—— 12/12 的障碍 = MKL vs OpenBLAS 的 sgeqrf 分块 1ulp，被 cond=1e2 放大到 1e-4 边界；换 torch 版本无效。
```
