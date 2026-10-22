# W23-VP506 · safetybelt Pass 经验移植到 lstsq（零额度、只出方案）

- 实例：VP-506 / node_id `g06-safetybelt-port`
- 对照对象：`work/v13-mixguard/code/op_kernel/linalg_lstsq.cpp`（351 行，md5 `ef23678c78bb0d7e0d8643c78b452812`，与 `submit/code` 同 md5 = 当前基线）
- 权威来源：`verimode3/reports/W21-RESULTS-20261019.md` 第 93–112 行（第六节，8 行表）；`总库/02-资料/外部账号-复用经验-20261019.md` 第 39–52 行（同一 8 条）；`总库/02-资料/10题目标与评分反推-20261019.md` L82（8 条，含「版本注释账本」）
- 本文件不改一行代码；所有改动均为**草案**，需在 `work/W23-*` 下另开变体再上机。

## 0. 结论

| 项 | 结论 |
|---|---|
| 假设前半「≥4 条可无风险移植」 | **成立，5 条**：扁平函数、静态 Tensor、单次 InitBuffer、编译期 shape 特化（S_CODE）、版本注释账本 |
| 假设后半「预计时间 −30~50%」 | **只能给预测，不能零额度确证**。可解释区间 −25~−45%（扁平函数主导），需真机 1 发对比 12 case 的 `pr` 序列 + `avgT` |
| 建议 verdict | **PASS**（J1–J4 判据全部满足；「−30~50%」按 J1 要求标为「需实验」，不冒充实测） |

**关于「9 条」的口径**：全库检索未找到 safetybelt「9 条手段」的权威单一名单（`grep -rn "9 条\|九条\|9条" 总库/02-资料/` 与 safetybelt 相关命中 0 条）。可复核的权威清单只有两份，去重合并后恰为 9 条：

- W21 第六节 8 行：S_CODE / 静态 Tensor / 扁平函数 / **单次 InitBuffer** / tile / GatherMask / 显式 V→MTE3 / 关键路径隐藏
- 10题文档 L82 8 项：S_CODE / 静态 Tensor / 扁平函数 / tile / GatherMask / 显式 V→MTE3 / tiling 读搬出关键路径 / **版本注释账本**

两者差异只有 1 个元素：前者有「单次 InitBuffer」无「版本注释账本」，后者反之。合并 = 9 条。下文按这 9 条逐条判定，并把「第 9 条 = 版本注释账本」的来源推断写清楚（若主控另有出处，只需替换第 9 行，不影响前 8 行结论）。

## 1. J1 · 9 条逐条判定

行号均指 `v13-mixguard/code/op_kernel/linalg_lstsq.cpp`。

| # | 手段 | 判定 | lstsq 现状（行号） | 理由 |
|---|---|---|---|---|
| 1 | 编译期 shape 特化 | **可移植（数值不变）** | `tiling_key_*.h` 只有 `DT_A` 一个模板参数（L6–14）；kernel 无 `TILING_KEY_IS`；`m/n/k/batch` 全运行期（L35 `mA=m;mN=n;mK=k;mBatch=batch`） | shape 变 `constexpr` 只做常量折叠，不改任何浮点运算顺序；`alignUp8(m)`（L37）与 `rowAlloc/tAlloc`（L62–69）常量折叠结果与运行期逐位相同 |
| 2 | 静态 Tensor（`LocalMemAllocator<UB>` + 手补 `InitSocStateImpl()`） | **可移植（数值不变）** | `TPipe pipe`（L58）+ 7×`TBuf`（L59）+ 7×`Get<float>()`（L76–82） | 只是 UB 分配方式；容量按 `judge-mechanism-20261019.md` §四 = 48–60 KB ≪ 192 KB，无溢出风险；C-06 已证「单块 + 手工切片」逐位等价 |
| 3 | 扁平函数（无 class/成员） | **可移植（数值不变）** | `class KernelLinalgLstsq`（L25–26），成员数据 L332–338，`Init/Process/SolveOne` 成员函数（L30/L53/L101） | safetybelt 实测 3454→2190 周期（−36.6%）；lstsq 每 batch 标量操作 0.25M–13.5M 次，QR 占 70–79%（见 `evidence/02-scalar-op-count.txt`），成员/tensor 取值提升正好落在这部分 |
| 4 | 单次 InitBuffer | **可移植（数值已真机证）** | 7 次 `pipe.InitBuffer`（L65–75） | `work/C-06` 已实现并上机（round 17）：12 case `pr` 与基线**逐位相同**（`1,0,0.7516,0,0,0,0,0,0,0,0,0.99875`），耗时 −0.9%~−3.4% |
| 5 | tile 策略（批量搬运） | **需实验** | 读侧**已**8 行块（L125–128 `cpIn(1, Re*mN*4,…)`）；写侧逐列（L139–143、L164–168），每 batch 2×(n+k) 次 32B DMA | 写侧可合批，但 `DataCopyExtParams` 的 `srcStride/dstStride` 单位是 32B block（不是字节），错一位就静默写错地址；必须真机 1 发验证 |
| 6 | GatherMask 内建掩码 | **不可移植** | 无掩码压缩需求；QR 是标量 Householder（L175–255），逐元素几何判定不存在 | W21 第六节已判：safetybelt 是逐元素几何判定（GatherMask/Select/Cast），与 QR 数值无关。lstsq 侧唯一近似物是「用 `DataCopy` 2D stride 替代转置的标量 `SetValue` 循环」（L132–135），属 tile/DMA 策略，不计入本条 |
| 7 | 显式 V→MTE3 完成边 | **已满足 / 无需移植** | 23 对 `SetFlag`/`WaitFlag`（MTE2_S / S_MTE3 / MTE3_S），如 L129–130、L137–138、L144–145 | lstsq 目前**无向量指令**（无 `V_MTE3`/`MTE2_V` 边，`grep` 命中 0），标量→DMA 边已全部显式。safetybelt 该条是**正确性**项（修潜在竞态），不是性能项 |
| 8 | 关键路径隐藏（tiling 标量 GM 读搬到输入 DMA 之后） | **已满足** | `GET_TILING_DATA_WITH_STRUCT`（L345）在入口、`Init`（L347）之前；标量 GM 读全在入口一次 | 与 safetybelt 同构。**但** lstsq 有更重的关键路径污染：7 处 `PRINTF`（L84/94/96/148/173/257/290），其中 6 处在 batch 循环内 |
| 9 | 版本注释账本 | **可移植（零风险，不改数值）** | 只有 L1–9 的 v6 注释 + 2 条硬约束；无版本/改动/实测数字表 | 纯文档；与 `trial-ledger.jsonl` 对齐即可 |

**计数**：可移植 5（#1 #2 #3 #4 #9）≥ 4 ✅；需实验 1（#5）；已满足 2（#7 #8）；不可移植 1（#6）。

## 2. J2 · 可移植项的具体改法

### P1（#3 扁平函数）— 收益最高、风险最低

- **目标**：L25–26 class、L100 `private:`、L332–338 成员数据、L101–108 的 8 个按值传参、L346–350 的对象构造。
- **改法**：
  1. 新增 POD `struct LstsqCtx { uint32_t m,n,k,batch,used,mp; uint64_t offAT,offAT0,offBT,offBT0,offEnd; GlobalTensor<DT_A> Ain,Bin; GlobalTensor<float> Sol,Res,Ws; };`
  2. `Init` → 自由函数 `__aicore__ inline void LstsqInit(LstsqCtx& c, GM_ADDR …)`，保留 L40–50 的 `SetGlobalBuffer` 与偏移计算**逐字不变**。
  3. `SolveOne(uint32_t b, LocalTensor<float> ubRow, …)`（L101–108，**8 个 LocalTensor 按值**）→ `__aicore__ inline void SolveOneFlat(const LstsqCtx& c, uint32_t b, LocalTensor<float>& ubRow, …)`；按值改按引用省 8 次对象拷贝，且避免栈上重复加载 base address。
  4. `Process` → `__aicore__ inline void LstsqMain(const LstsqCtx& c, …)`；入口 L341–351 去掉 `KernelLinalgLstsq<DT_A> op;`，直接调两个自由函数。
- **预期收益**：safetybelt 实测 −36.6%（3454→2190 周期）。lstsq 侧保守取 −20~−35%（QR 3a/3b 内层每迭代有 2×`GetValue` + 1×`SetValue`，即每迭代 3 次 tensor 基址+偏移计算，扁平化后可提到循环外）。
- **风险**：低。约束是 **`tsum_add` 的调用顺序、`alpha/beta` 公式（L188–200）、回代的 `xj`（L270）、residuals 的累加顺序（L302–320）一字不改**。验证：真机 1 发，12 case `pr` 序列须与基线逐位相同。

### P2（#2 静态 Tensor + #4 单次 InitBuffer，合并做）

- **目标**：L58–59、L65–82。
- **改法**（在 C-06 已有「单块 TBuf + 手工切片」之上再进一步，或直接采用 C-06）：
  ```cpp
  AscendC::InitSocStateImpl();                              // 手补，必须早于 Alloc
  AscendC::LocalMemAllocator<AscendC::TPosition::VECCALC> alloc;
  const uint32_t segRowB = rowAlloc * 4u + 32u;
  const uint32_t segTB    = tAlloc   * 4u + 32u;
  const uint32_t segColB  = mMp      * 4u + 32u;
  const uint32_t segSolB  = (mN * mK + 7u) / 8u * 32u + 32u;
  const uint32_t totalF   = (segRowB + segTB + 4u * segColB + segSolB) / 4u;
  AscendC::LocalTensor<float> ubAll = alloc.Alloc<float>(totalF);
  // 切片偏移（float，均为 8 的倍数 ⇒ 32B 对齐；同 C-06 的 offRow/offT/offCol/…）
  ```
- **预期收益**：safetybelt 侧「省 InitSocState/Init 开销」「省 75–87 指令」；lstsq 侧**单次 InitBuffer 的真机实测只有 −0.9%~−3.4%**（C-06 vs v13-mixguard，大 case 323443→320378 ms）。静态 Tensor 在此之上能再省一次 TPipe 构造，量级同阶。**不要指望这条贡献 30%。**
- **风险**：中低。① UB ≤ 192 KB（现 48–60 KB，安全）；② 每段起点 32B 对齐（`segXxxB` 全是 32 的倍数，`/4` 后是 8 的倍数）；③ `InitSocStateImpl()` 必须在 `Alloc` 之前，否则拿不到正确 UB 基址；④ 本地无 Ascend 工具链（`/usr/local/Ascend` 不存在），无法二次编译验证 API——API 可用性的依据是 W21 第六节 safetybelt kernel L105–114 的实测代码。
- **数值**：不变。C-06 已真机证明 `pr` 序列逐位一致（`evidence/04-c06-vs-baseline.txt`）。

### P3（#1 S_CODE 特化）

- **目标**：`op_kernel/tiling_key_linalg_lstsq.h`（L6–14）、`op_host/linalg_lstsq.cpp` L27–28 与 L42 之后、kernel L35 与 L53。
- **改法（不用高级 TPL 宏的保守版，先落一档验证机制）**：
  - kernel 增加 `template <uint32_t M, uint32_t N, uint32_t K, uint32_t B> __aicore__ inline void LstsqBody(const LstsqCtx& c, …)`，内部把 `c.m` 等替换为模板常量；
  - 入口加 `if (TILING_KEY_IS(0x0100u)) { LstsqBody<1024,512,64,4>(…); } else if (…其他档…) else { LstsqBody<0,0,0,0>(…) /* 运行期回退 = 现有代码 */ }`；
  - host 在填完 `tiling->m/n/k/batch`（L42）后算出 `sCode`（未知 shape → 7），`tiling->sCode = sCode;`，并把 `ASCENDC_TPL_SEL_PARAM(context, DT_A)`（L28）扩成带 `sCode` 的形式（`ASCENDC_TPL_ARGS_DECL` 里加 `ASCENDC_TPL_UINT_DECL(S_CODE, …)`）。
- **预期收益**：safetybelt 实测「首个输入 DMA 前 0 次 tiling 读」；lstsq 侧另外把 QR 内层 `for (i=j; i<mA; ++i)`（L184/L193/L213/L217/L234/L238）的上界常量化，配合 P1 可让编译器少做边界判断。
- **风险**：中。① 未知 shape 必须有回退档（safetybelt 同款 S_CODE=7）；② 7 份模板实例 → 二进制膨胀、icache 压力，**可能反而变慢**；③ `sCode` 与运行期 shape 必须严格一致，否则 `LstsqBody` 内常量与 `tiling_data` 冲突 → 越界读写。
- **数值**：不变（常量折叠不改变浮点运算顺序）。

### P4（#9 版本注释账本）

- **目标**：L1–9 文件头。
- **改法**：加一张 `| 版本 | 日期 | md5 | 改动 | 真机 avgT / 12-case pr |` 表，每发一条补一行，与 `trial-ledger.jsonl` 的 `variant/round/submission_id` 对齐。已有 v6→v13 的历史可从 ledger 反填。
- **收益/风险**：0 性能收益，风险 0，不改数值。

## 3. J3 · 优先级表 + 数值影响标注

排序依据：`(收益 × 确定性) / (实现风险 × 验证成本)`。W23 主控的硬约束是**不以性能换 Pass**，所以「可能改变数值」的一律置后且默认不做。

| 优先级 | 项 | 对应手段 | 预期收益 | 实现风险 | **改数值?** | 为什么这个顺序 |
|---|---|---|---|---|---|---|
| **P1** | 扁平函数（自由函数 + `const&` 传参） | #3 | −20~−35%（safetybelt 实测 −36.6%） | 低 | **否**（运算顺序逐字不变） | 唯一「高收益 + 低风险 + 不改数值」项；QR 标量循环占 70–79%，作用面最大 |
| **P2** | 单次 InitBuffer → 静态 Tensor（合并成一次 alloc） | #4 → #2 | −1~−4%（已实测）+ 少量 Init 开销 | 中低 | **否**（C-06 已真机证） | 已有 C-06 代码可直接复用；顺手把 TPipe 去掉，零额度过一次真机即可同时验两条 |
| **P3** | S_CODE 特化（先只上 1–2 档 + 回退） | #1 | 不可单独量化，与 P1 叠加 | 中 | **否**（常量折叠） | 收益依赖 P1/P2 已落地；二进制膨胀有反效果风险，所以放第三 |
| **P4** | 版本注释账本 | #9 | 0 | 0 | **否** | 纯文档，随手做 |
| **P5** | 移除 7 处 `PRINTF`（L84/94/96/148/173/257/290） | 附加（非 9 条） | **未知，可能是最大项** | 低 | **否** | 但 W23 正靠 `P1/P9 done b=` 看 batch 进度 ⇒ **Pass 达 10/12 之后再删**，本轮保留 |
| **P6** | 写侧批量 DMA（tile 合并） | #5 | 中（safetybelt tile −21~−32%，不能直接外推） | **中高** | 理论否，实现易静默写错 | stride 语义按 32B block 计，错一位就错地址；需独立真机 1 发 |
| **P7** | 双缓冲流水（把 `WaitFlag` 后移） | #7 的性能侧延伸 | 中 | **高** | 同步写错 → 读到未完成数据 | safetybelt 的偶发 WA 正是这类竞态；当前「Set 后立即 Wait」最安全 |
| **—** | GatherMask 压缩 | #6 | — | — | — | **不可移植**，不做 |

**「会改变数值、必须避免」清单**（任何方案都不得触碰）：

- `tsum_add`（L18–23）的 TwoSum 结构与调用顺序（L186/L192/L195/L214/L235/L319）
- QR 的 `nrm / alpha / v0 / vtv / beta` 公式与符号判定（L188–200）
- `ubC -= ubV * w` 的更新形式（L218/L239）与 `w = (w+wC)*beta`（L216/L237）
- 回代 `xj = ubX[jj] / ubCol[jj]` 与消元顺序（L270–274）
- residuals 的 `ubC += ubCol*xj` 与 `r*r` 累加顺序（L302–320）
- `solution[n*k-1]` 的置 0 / 列均衡等 W20 已定策略（不在本 kernel 文件，但同属禁区）

以上任一项被改动 ⇒ 必须按 W23 goal-card 的「零信息不发」原则重新走一轮数值论证，**不得混在性能 PR 里**。

## 4. J4 · 未修改任何代码的证明

- 本实例全程只读：`cat`/`grep`/`diff`/`md5sum`/`ls`，未调用任何写文件工具改源码。
- kernel md5 前后一致：`ef23678c78bb0d7e0d8643c78b452812`（与 W23 goal-card 记录的基线 md5 相同）。
- 本文件是**新增**的 notes，不改任何 `submit/code` 或 `work/*/code`。
- 复现：`md5sum /home/wzh/go/cannjudge/lstsq/work/v13-mixguard/code/op_kernel/linalg_lstsq.cpp`，应输出上述值。

## 5. 复现命令

```bash
# 1) 对照对象与规模
wc -l /home/wzh/go/cannjudge/lstsq/work/v13-mixguard/code/op_kernel/linalg_lstsq.cpp   # 351
md5sum /home/wzh/go/cannjudge/lstsq/work/v13-mixguard/code/op_kernel/linalg_lstsq.cpp \
       /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp

# 2) 9 条来源
sed -n '93,112p' /home/wzh/go/verimode3/reports/W21-RESULTS-20261019.md
sed -n '39,52p' "/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/02-资料/外部账号-复用经验-20261019.md"
grep -rn "9 条\|九条\|9条" "/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/02-资料/" | grep -i "safety\|pass\|手段"   # 空

# 3) 单次 InitBuffer 逐位不变（真机历史）
diff -u /home/wzh/go/cannjudge/lstsq/work/v13-mixguard/code/op_kernel/linalg_lstsq.cpp \
        /home/wzh/go/cannjudge/lstsq/work/C-06/code/op_kernel/linalg_lstsq.cpp
python3 - <<'PY'
import json
rows={}
for l in open('/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl'):
    r=json.loads(l); rows[r['round']]=r
for rn in (3,17):
    print(rn, [round(c['pr'],6) for c in rows[rn]['cases']])
PY

# 4) 标量操作占比
python3 instances/VP-506/evidence/02-scalar-op-count.py
```

## 6. 待办 / 未覆盖

1. **−30~50% 未实测**：需在 `work/W23-safetybelt-port/` 落地 P1+P2，真机 1 发，比 `avgT` 与 12 case `pr` 序列。零额度下无法完成 ⇒ 本报告只给预测。
2. **第 9 条口径**：若主控的「9 条」另有所指（例如把「tile」拆成「尺寸」+「搬运形状」两条），第 9 行替换即可，前 8 行结论不变。
3. **本地无 Ascend 工具链**（`/usr/local/Ascend` 不存在），`LocalMemAllocator`/`InitSocStateImpl`/`TILING_KEY_IS` 的具体签名未在本机编译验证，依据是 W21 第六节对 safetybelt 源码的引用。
