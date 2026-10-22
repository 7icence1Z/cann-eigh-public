# 目标卡 · VP-620

- 假设：当前 eigh latest（W24-V610-rowdma）比 01:53 的基态慢 10.7%（411s vs 371s 整批），pr 逐位相同；重建基态为可提交变体并校验 md5，即可一键回滚。
- 判据：

```
J1 从 eigh/submit/code 与 variants/safe128 比对，确认哪一份对应 01:53 提交（pr 0.6566）的代码；给出 4 文件 md5。
J2 重建 variants/W25-V620-baseline/（4 文件），与 submit/code 逐文件 md5 相同。
J3 语法编译 rc=0。
J4 产 submit-candidate（campaign=eigh，variant=W25-V620-baseline）+ 回滚判据（提交后应回到 pr 0.6566、整批 ≈371s）。
node_id=w25-o1-baseline。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
