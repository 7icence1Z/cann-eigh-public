# w97-halfbatch —— 真减 3/4 + 金丝雀（量化 n=256 的墙）

基线 `w86-g256`，**n<=200 的数值逐字不变**，只加两段代码（+15 行，无删除）：

```cpp
// 1) 金丝雀：证明提交件里确实是这份代码
if (n == 64 && blkIdx == 0) {
    __gm__ float* const canaryP = reinterpret_cast<__gm__ float*>(workspace_);
    float acc = canaryP[0];
    for (int64_t i = 0; i < 2000000; ++i) acc = acc * 1.0000001f + canaryP[i & 1023];
    if (acc < 0.0f) canaryP[0] = acc;
}

// 2) 真减 3/4：与「几核」无关
for (int64_t b = batchStart; b < batch; b += batchStride) {
    if (n > 200 && b != 0) continue;
```

> ⚠ **第一次上机的教训**：金丝雀最初写的是 `McBlockIdx()` —— 那是 hostsim 替身头里的
> **私有辅助函数，真机工具链里不存在**，结果 12 个用例全 **Compile Error**。
> 已改用 `blkIdx`（= `GetBlockIdx()`，函数顶部 L3165 已有）。并新增
> `tools/check_toolchain_symbols.py` 做上机前静态拦截（见 NOTE 末尾）。

## 为什么不用 w96 的写法

w96 用的 `if (b != batchStart) continue;` 在 `SetBlockDim(40)`、`parOk=false`
（`batchStart=blkIdx`、`batchStride=blkNum=40`）下**是空操作**：核 0–3 本来就各算 1 个矩阵。
线上结果（tc3 仍 RE，1/12）与本地签名 `blocks=40 → pr=1.0` 完全一致。
`b != 0` 才是「无论几核都真减 3/4」。

## 本地签名（已实测，blocks 1 和 40 都验证）

```
n=64  b=1 blocks= 1: pr_sign=1.0000 kernel_ms=17.6   ← 金丝雀在跑（基线 10.5）
n=256 b=4 blocks= 1: pr_sign=0.2979 kernel_ms=156    ← 只算 1/4
n=256 b=4 blocks=40: pr_sign=0.2979 kernel_ms=168    ← 并行布局下也真减 3/4
n=200 b=2 blocks= 1: pr_sign=1.0000 kernel_ms=428    ← 未受影响
```

## 上机判读表

| 观察 | 含义 | 下一步 |
|---|---|---|
| tc2 用时 78 → ~180 ms | 金丝雀生效 ⇒ 构建里确实是这份代码 | 下面的解读才可信 |
| **tc3 返回**，pr≈30%，T < 1.958 s | 批量是**顺序**的 ⇒ 满批 = 4T，**① 坐实并拿到确切倍数** | 照 4T 与 1958 ms 的差决定要不要继续提速 |
| **tc3 返回**，T ≈ 0.6–1.0 s（≈单矩阵） | 平台是 4 核并行 ⇒ 满批墙上就等于 1 个矩阵 ⇒ **RE 与时间无关** | 转分段定位设备异常 |
| **仍然 RE** | 单矩阵本身已超墙（缺口 ≥4×） | n=256 只能靠重写级提速 |

**返回即不连坐**：tc4–tc12 照常跑，最坏也只是把 tc3/tc9 从 RE 换成 WA。

## 上机前必跑

```powershell
python tools\check_toolchain_symbols.py <变体目录>
```

它会把「引用了 hostsim 专属符号」这类**本地全绿、真机全 Compile Error** 的坑挡在提交之前。
