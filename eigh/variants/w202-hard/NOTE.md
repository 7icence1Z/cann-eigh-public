# W199：n>256 的 int32 工作区欠分配 —— tc3/tc9 的真正病根

> ⚠ **说明段与 `w199-iwork512, w201-tf256` 完全相同** —— 高度疑似从底座复制、未按本变体更新。
> 说明段只作线索，**不要当作本变体的权威描述**；下面 `VREC:AUTO` 段里的 md5 / 底座 diff / 真机提交才是可信事实。

## 一句话

真实用例集里 **tc3/tc9 是 n=512，不是 n=256**。而 `iFloats` 在 n>256 时只给 UB 里 **8 个
int32**，GM 路径却需要 `6*(n+8)=3120` 个 —— **越界 3112 个 int32 悄悄写坏相邻 UB 缓冲**。
改成全 n 都用 `6*(n+8)` 后，两个 n=512 用例都变成 **0 错**。

```
n512_b01_L_random_garbage   λ错=0 列错=0 占比=0.0000%  orth=2.8e-05 rec=1.3e-06
n512_b01_U_degenerate       λ错=0 列错=0 占比=0.0000%  orth=2.7e-05 rec=1.2e-06
真实用例集 14/14 PASS      n≤200 与 w189 逐位相同
```

## 一、关键转折：找到了真实用例集

之前所有 n=256 的分析都建立在错的尺寸假设上。真实用例集在

```
D:\cann2026\CANNJudge-总库\01-核心资产\eigh工程\ref\cases   （16 例 + manifest.json）
```

用 `tools/hostsim/refcases.py` 可以直接跑。用例构成：

| 用例 | n | batch | uplo | 种类 |
|---|---|---|---|---|
| n001 … n033 | 1~33 | 1~64 | L/U | random / garbage / degenerate |
| n100_b08_* | 100 | 8 | L/U | degenerate+garbage / random |
| **n512_b01_L_random_garbage** | **512** | **1** | L | random+garbage |
| **n512_b01_U_degenerate** | **512** | **1** | U | degenerate（间隙 1.3e-4） |
| n512_b64_* | 512 | 64 | L/U | 同上 |

**w189 在这 16 例里 n≤200 的 12 例全 PASS** ⇒ 平台丢分的只可能是 n=512。
而 w189 对 n>200 是早退 ⇒ 输出全零 ⇒ **100% 错、4μs** —— 与平台 tc3/tc9 的
`100.00% @4.06μs / 4.03μs` 完全对上。**tc3/tc9 = n=512。**

另外：平台 `tc3` 最优用时 2.12ms、`tc9` 最优用时 2.15ms，两者几乎相同
⇒ **同规模，都是 batch=1**（b=64 的最优用时不可能只差 0.03ms）。

## 二、根因定位过程

| 步骤 | 手段 | 结论 |
|---|---|---|
| 1 | hostsim 跑 `n512_b01_*` | 直接 `[UB-OOB] SetValue off=16 n=16` 越界 |
| 2 | 给 `TBuf::Get` 加基址日志 | 越界缓冲 `bytes=32` ⇒ `store_.size()=32/4+8=16` 个元素 |
| 3 | 核对 `InitBuffer` 清单 | n=512 时只有 `iFloats=8` 会产出 32B |
| 4 | 核对调用方 | GM 路径 `it = tI.Get<int32_t>()` 传 `IW/IQ/IX/IC/IP/CT` 六段，需 `6*(n+8)` |

```cpp
// 错：
const int64_t iFloats = (n <= 256) ? (6 * (n + 8)) : 8;   // n=512 ⇒ 只有 8 个 int32
// 对：
const int64_t iFloats = 6 * (n + 8);                      // n=512 ⇒ 3120 个 int32 = 12480 B
```

n=512 时六段索引 `IW=0, IQ=(n+8), IX=2(n+8), IC=3(n+8), IP=4(n+8), CT=5(n+8)`
最大到 `6*(n+8)-1 = 3119` ⇒ **越界 3112 个 int32 = 12.4 KB**，落在相邻 UB 缓冲上。
设备侧不做边界检查，所以不崩、只是把结果写坏 —— **这正是 tc3「只错 0.10%」的形态**；
对另一些数据写坏得更严重时，就是 **tc9 的 Runtime Error**。

UB 预算：n=512 时总量约 162 KB < 可用 188416 B，放得下。

## 三、验证

### 真实用例集 14/14 PASS（n=512 b=64 两例未在本地跑）

```
n001_b01_L_random                PASS  λ坏=0 orth=0.00e+00 rec=0.00e+00
n003_b01_L_random_garbage        PASS  λ坏=0 orth=6.48e-08 rec=8.40e-08
n003_b01_U_random_garbage        PASS  λ坏=0 orth=6.55e-08 rec=5.04e-08
n004_b01_L_random                PASS  λ坏=0 orth=1.10e-07 rec=8.02e-08
n005_b01_U_random_garbage        PASS  λ坏=0 orth=1.03e-07 rec=7.18e-08
n007_b04_L_random_garbage        PASS  λ坏=0 orth=2.02e-07 rec=9.47e-08
n008_b64_L_random                PASS  λ坏=0 orth=2.74e-07 rec=8.53e-08
n008_b64_U_random_garbage        PASS  λ坏=0 orth=2.46e-07 rec=8.04e-08
n033_b01_L_random_garbage        PASS  λ坏=0 orth=6.31e-07 rec=1.10e-07
n033_b01_U_degenerate            PASS  λ坏=0 orth=1.22e-10 rec=3.38e-08
n100_b08_L_degenerate_garbage    PASS  λ坏=0 orth=6.05e-06 rec=5.91e-07
n100_b08_U_random                PASS  λ坏=0 orth=6.11e-06 rec=6.13e-07
n512_b01_L_random_garbage        PASS  λ坏=0 orth=2.84e-05 rec=1.25e-06  1.4s
n512_b01_U_degenerate            PASS  λ坏=0 orth=2.67e-05 rec=1.18e-06  1.5s
```

### n≤200 逐位不变

`iFloats` 对 n≤256 新旧表达式**完全相同**（都是 `6*(n+8)`），故理论上必然逐位相同，
实测也确认：

```
n= 16/64/15/50/200 × uplo 0/1 共 10 个形状：dλ=0.00e+00  dV=0.00e+00
```

### 自查

| 项目 | 结果 |
|---|---|
| devcheck | PASS |
| 本地官方 12-case | 12/12 |
| guard | PASS |
| 真实用例集 | 14/14 |
| n≤200 逐位 | 10/10 相同 |

## 四、平台预期

| 若 tc3/tc9 的真实身份 | 预期 |
|---|---|
| `n512_b01_L_random_garbage` + `n512_b01_U_degenerate`（最可能） | 两者都 0 错 ⇒ **12/12** |
| 其中一个是 `n512_b64_*` | b=64 时 `nSub=40/64=0` ⇒ 输出全零、**快速失败不崩** ⇒ 丢 1 例 ⇒ 11/12 |

**关键改善**：越界 bug 修掉后，n=512 不再有"崩掉连坐 tc10-12"的风险 ——
即使某一例答错，也是干净的 Wrong Answer，不会把后面打成 Skipped。

对比历史：

| 版本 | n=512 行为 | 平台结果 |
|---|---|---|
| w189（8/12 最好成绩） | 早退，100% 错 @4μs | 8/12 |
| w190（n>200 打开，int32 越界仍在） | 算完，0.10% 错；另一例 RE | 5/12（tc9 崩，tc10-12 连坐） |
| **w199** | **0 错** @1.4s，无越界 | **预期 10~12/12** |

## 五、为什么 n=256 那批修复仍然要保留

w196/w198 在 n=256 上修掉的 NaN 传播（`dlaed3` 三处 + `dlaed4` 兜底）与本题的
n=512 越界是**两个独立缺陷**：

- n=512 走 GM 路径，`iFloats` 越界会破坏 IWORK 六段 ⇒ 索引错乱 ⇒ 结果全错/崩溃；
- n=256 走同一条 GM 路径，int32 够用，但 `dlaed3` 的 NaN 会让整段合并失效。

两者都已修。n=256 的 chain-1e0..1e6 极端数据从「212 个 λ 错 + 79 列 NaN」变成
「0 NaN、2 个 λ 略偏」。
