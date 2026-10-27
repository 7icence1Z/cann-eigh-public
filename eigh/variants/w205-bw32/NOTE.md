# w205-bw32（**已损坏，禁止提交**）：直接改小 `kBackW`

> ⚠ **本变体在 n=64 / n=200 上直接崩溃，不要提交。** 保留仅作为「kBackW 兼任尺寸下限」的证据。

## 改了什么

把 `constexpr int64_t kBackW = 128;` 改成 `32`。

## 结果：崩溃

```
[HOSTSIM] n=64 batch=4 uplo=0 mode=9 seed=0 ws=4419584 floats blocks=40
[UB-OOB] SetValue off=40 n=40
```

n=16/15/50 正常（它们的 `kBW = min(n, kBackW)` 本来就 < 32，未受影响），
**n=64 与 n=200 全部运行失败**。

## 原因

`kBackW` 兼任两个角色：

1. 回溯分块宽度 `W = kBW = min(n, (n>200)?64:kBackW)`；
2. `svNeed = (n>200) ? 128 : kBW` ⇒ `svFloats` 的下限，
   而 GEMM 的 `ac` 需要 `kcS = min(k,128)` 个槽（n=64 时正好 64）。

`kBackW=128` 恰等于 `kcS` 的上界，两个角色同时满足。降到 32 后 `tSv` 只剩 32 槽，
`ac` 写到第 40 个槽就爆。

## 正确做法

**保持 `kBackW = 128`（尺寸语义不变），只改传给 `M1DBacktransformGmVec` 的 `W` 参数**
—— 见 `w206-bw32v2`。
