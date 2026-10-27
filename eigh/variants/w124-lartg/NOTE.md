# w124-lartg —— 修 `M1DDlartg` 的下溢 NaN（退化/秩亏输入 100% NaN 的真根因）

## 1. 根因（本轮挖到的真 bug）

`M1DDlartg`（Givens 旋转）用的是朴素式：

```cpp
TwoFloat d = tf_sqrt(tf_add(tf_mul(f, f), tf_mul(g, g)));   // sqrt(f²+g²)
c = |f|/d;  rr = sign(f)·d;  s = g/rr;
```

**当 |f|、|g| 同时小于 ~1e-19 时，f²+g² 在 f32 下直接下溢成 0** ⇒ `d = 0` ⇒
`c = 0/0 = NaN`、`s = 0/0 = NaN` ⇒ 整条特征向量/特征值链路全变 NaN。
（反方向 ~1e20 会溢出成 inf，同样炸。）

LAPACK 的 DLARTG 本来就用**比值缩放**避免这件事（`t = 小/大`、`d = 大·sqrt(1+t²)`）；
同文件里的 `M1DDlaev2` 也已经是正确写法（`rt = 大·sqrt(1+r0²)`）——**只有 lartg 漏了**。

最小复现（0.1 s）：

| 输入 | 修前 | 修后 |
|---|---|---|
| `n=15, A=ones` | λ 3 个 NaN、V 45 个 NaN | **0 NaN**，orth 9.9e-08 |
| `n=64, A=ones` | 全 NaN | **0 NaN**，orth 6.8e-07 |
| `n=256, A=ones` | 全 NaN | **0 NaN**，orth 8.1e-06 |
| `n=256, A=rank3` | 全 NaN | **0 NaN**，orth 1.5e-05、refac 8.6e-07（判据全过） |

定位过程：n=15 单叶子复现 → 在 dsteqr 的 QR 迭代里插桩 → 第一块 L=3/LEND=1 的第 3 轮
`G = (D(L-1)-P)/(2E(L-1))` 变 NaN → 内层 `M1DDlartg(3.03e-28, -2.87e-28)` 两个入参都
落在 1e-28 量级 ⇒ f² 下溢。

## 2. 修法（保常规分支逐位不变）

只在 `d` 落进 `(0,1e-30]` / `(1e30,inf)` / NaN 时改走缩放分支：

```cpp
TwoFloat d = tf_sqrt(tf_add(tf_mul(f, f), tf_mul(g, g)));
if (!(d.hi > 1.0e-30f) || !(d.hi < 1.0e30f)) {
    const TwoFloat af = tf_copysign(f, tf_mk(1.0f)), ag = tf_copysign(g, tf_mk(1.0f));
    TwoFloat t, big;
    if (ag.hi > af.hi) { t = tf_div(af, ag); big = ag; }
    else               { t = tf_div(ag, af); big = af; }
    d = tf_mul(big, tf_sqrt(tf_add_f(tf_mul(t, t), 1.0f)));
}
```

⇒ **正常量级的数据一个 bit 都不变**（门禁第 4 项 n≤200 与 w100 逐位相同，已实测），
只在本来必炸的输入上生效。

## 3. 这一发同时带上的 n=256 修复（= w123）

| 项 | w120（已上平台） | **w124** |
|---|---|---|
| UB 占用 n=256 | 90,592 B | 90,592 B |
| workspace n=256 b=4 | 29.11 MiB（> 真机上限） | **19.28 MiB** |
| n>200 批处理 | 4 核各 1 切片并行 | **0 号核单切片串行**（耗时同为 ≈560 ms） |
| 退化输入 | 全 NaN | **全过** |

workspace 依据：tc6（n=200 b=2，20.01 MiB）Pass、tc3（n=256 b=4，29.11 MiB）100% 错
⇒ 真机可用量卡在 (20, 29] MiB；单切片后 19.28 MiB 正是 W45 真机验证过 n=256 的配置。

## 4. 验收

判分三判据 sweep 全 PASS；n≤200 与 w100 **逐位相同**（200/64/50/16/15）；
投毒 nan/big/rand 6/6 一致；工具链门禁 OK；n=256 退化输入（ones/rank3）判据全过。

## 5. 判读表

| 平台结果 | 结论 |
|---|---|
| tc3/tc9 Pass | **10/12**——workspace 上限 + lartg 下溢两条都修对了 |
| tc3 有耗时但 WA | 申请量不是主因 ⇒ 下一步单变量测 lartg（把 w123+此修复拆开） |
| tc3 仍 RE | 退回 w120 并行映射，只留 lartg 修复 |
