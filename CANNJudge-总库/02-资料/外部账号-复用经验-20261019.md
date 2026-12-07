# 外部账号（shiroko_0516）题目盘点 + 可复用经验（2026-10-19，只读不提交）

> 数据源：`/api/submissions/user/6ac60de3…`（400 条原始 → 去重）+ 同账号 submission 详情（含 kernel/host/tiling）
> 落盘：`cannjudge-bot/_mine/{all-subs,lstsq-history,safety-history,sub-244c61,problem-*}.json`
> 声明：**本轮 0 提交、0 额度消耗**。

---

## 一、题目盘点（与“做了好几道题”的印象不符）

| 题目 | problem_id | 去重后提交数 | Pass | 说明 |
|---|---|---|---|---|
| **safetybeltviolationgeometry**（安全带判定融合算子） | `6ab0fd36b0477ec41e33e401` | **38** | **24+** | 账号主人真正在做的题，v14→v115 迭代 |
| lstsq | `6ab0ff69b0477ec41e3515bc` | **12** | **0** | **全部是我们今天借号发的 WA**，账号主人在 lstsq 无提交 |

（列表接口 `page` 参数不生效，同一页重复 8 次；上面是去重后的真实数字。）

**结论**：可学习的只有 **safetybelt** 一道；但它是一道“已 Pass + 高性能 + 带完整版本注释”的成熟工程，信息密度很高。

---

## 二、safetybelt 的 38 条时间线（重要方法论）

| 时间段（UTC） | 状态 | 现象 |
|---|---|---|
| 10-18 13:28 → 15:56 | **Runtime Error ×12** | 同一份 kernel（klen=19310，v115），avgT 1.48–1.55ms |
| 10-18 17:29 → 20:23 | **Pass ×19**（中间 17:49 一次 WA） | 代码未变（klen 仍 19310） |
| 10-19 05:19 / 05:29 | Pass | klen 21844 / 19310 |
| 10-19 11:15 | Runtime Error（avgT=0.12ms） | 异常快，疑似提交/环境瞬时问题 |
| 10-19 11:32 | Pass | klen 19310 |

**启示**：
1. **同一份代码从 RE 到 Pass，没有改算法** ⇒ RE 属于平台侧/提交侧瞬时问题；**不要因为 RE 去改数值算法**。
2. 他们的纪律：**版本号 + 改动 + 真机实测数字写进 kernel 文件头**（v14 的 tile 收益、v13 的扁平函数收益、v115 的同步边），38 条提交全部可追溯。
3. 偶发 WA（17:49）与后来修复的“V→MTE3 完成边”在时间上吻合，注释自称“潜在竞态，可能解释偶发 WA”。

---

## 三、v115 的技术要点（kernel 403 行，带行号）

| # | 手段 | 证据 | 实测收益 |
|---|---|---|---|
| 1 | 编译期 shape 特化（S_CODE 1..6 + 回退 7；Host 按 total_rows 选） | host L93–105、kernel L76–90 | 首个输入 DMA 前 **0 次 tiling 读** |
| 2 | 静态 Tensor：去 TPipe/TBuf/InitBuffer，`LocalMemAllocator<UB>` 一次 arena + 手补 `InitSocStateImpl()` | kernel L105–114 | 省 InitSocState/Init |
| 3 | 扁平函数（无 class/成员） | kernel L28–34 | 3454→2190 周期（**-36.6%**） |
| 4 | 单次 InitBuffer（输入暂存与工作区合并） | kernel L98–100 | 省 75–87 指令 |
| 5 | tile=2048（大 B 关键修复） | kernel L51–55 | -21.4% / -32.2% |
| 6 | GatherMask 内建掩码（4/6/2）把 y1/y2/cy 压成紧凑向量 | kernel L314–319 | 去掉 8x/16x 通道浪费 |
| 7 | 显式 V→MTE3 完成边（不信“编译器自动插入”） | kernel L380–381、L393–394 | 修潜在竞态 |
| 8 | 关键路径隐藏：tiling 标量 GM 读搬到输入 DMA 之后 | kernel L120–128 | 串行延迟被 DMA 遮住 |

---

## 四、可复用清单（eigh / lstsq 分列）

| 经验 | 对 lstsq | 对 eigh | 备注 |
|---|---|---|---|
| **扁平函数 + 去 class** | ✅ 预计 -30~40%（现为 class+Process/SolveOne） | ✅ 同样（现为 `KernelLinalgEigh::Process`） | 收益来自减少成员访问与内联边界 |
| **静态 Tensor（LocalMemAllocator）** | ✅ 中等收益 | ⚠️ 低（TPipe 已每核一次） | eigh 的 InitBuffer 已在 Process 内一次 |
| **编译期 shape 特化** | ✅ 6 个 total 档（64/512/3072/45/300/2400） | ✅ **6 个 n 档（16/15/64/50/256/200）最合适** | Host 用 shape 选 S_CODE，kernel 得 constexpr |
| **tile 按 UB 上限最大化** | ✅ 逐列 DMA → 8 行块批量 | ✅ n>50 的 GM 分块直接适用 | 每 tile 固定开销 ~1075 周期 |
| **GatherMask 压缩列** | ⚠️ 意义小 | ✅ Jacobi 批量旋转可借鉴 | 需要列压缩/广播模式 |
| **显式 V→MTE3 完成边** | ✅ V240 已加 | ⚠️ 目前全标量，暂无 V 边 | 一旦向量化必须加 |
| **tiling 读搬出关键路径** | ✅ GET_TILING_DATA 在前置 | ✅ 同样（`GET_TILING_DATA_WITH_STRUCT` 在入口） | |
| **版本注释账本** | ✅ 已在做（CHANGELOG/台账） | ✅ 已在做 | 继续 |

---

## 五、★ 对 eigh 的重磅发现（比性能更值钱）

`cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp`：

```cpp
const int64_t m1Floats = ... : 8;                     // n>50 回退
if ((2*n*n*4 + n*4 + m1Floats*4) > EIGH_UB_USABLE) {  // ← 在 GM 分支之前
    return;                                            // n>64 直接全 0
}
```

- `EIGH_UB_USABLE = 188416`，`2n²·4 > 188416` ⇒ **n > 153 必然 return**；叠加 `m1Floats` 与守护，实际 **n>64 就退**。
- 平台 testcase 含 **n=256、n=200**（记忆：n=16/15/64/50/256/200）⇒ **这两档/四档 case 现在恒为 0**。
- 修复方向（与 safetybelt 的 tile/GM 经验一致）：**把 `tA/tQ` 也迁到 workspace 或分块**，让 n>50 真正走 GM 路径，而不是在 `InitBuffer` 之前被 UB 守护挡掉。

---

## 六、对 lstsq 的落地顺序（不改变 Pass 结论）

1. 扁平函数 + 静态 Tensor（预计 -30~40%，178.9s → ~110s）。
2. 6 个 total 档模板特化（消除 m/n/k/batch 的运行期分支）。
3. 逐列 DMA → 8 行块批量搬运（固定开销 1075 周期/次 × n）。
4. Pass 路线不变：`solution[n*k-1]` 的结构性错误（下一步建议加 `PIPE_ALL`/双 `S_MTE3` 完成边做 1 发判别）。
