# 目标卡 · L-14

- 假设：m=n 时 residuals 为空张量，kernel 的 if(mA>mN) 已正确跳过
- 判据：

```
1) 代码路径核对（if 条件与输出指针）
2) 仿真 --m=64 --n=64 --k=4 与 numpy 对拍，residuals 不参与
3) 给出 PASS/FAIL

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
