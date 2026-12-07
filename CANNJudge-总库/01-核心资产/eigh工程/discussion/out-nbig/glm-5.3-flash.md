# 评审结论

## Q1：n≤88 直接扩展 —— 可行，但有一类静默陷阱

数值层面无新风险（同一套 two-float + dsteqr 逐行翻译，轨迹不随内存布局变化）。真正的坑全在工程侧：

1. **常量 24 扫荡（最重要）**：`InitBuffer(tM1, 6*24*sizeof(float))` 只是冰山一角。所有“一次向量指令覆盖整行”的写法（DLASR 行广播、内层范数/旋转）隐含 n≤24 假设，n=25 起静默截断、只错不炸。每一处 mask/repeat/尾块都要改成 `CeilDiv(n,VL)` 驱动。
2. TBuf 大小运行时化：`InitBuffer` 接受运行期 size，用 tiling 的 n 即可；判定改 `24LL*n*n + 杂项 ≤ 188416`（int64）。
3. **字节数要算干净**：n=88 主体 185856，加 d/e/tau two-float（3×88×8=2112）+ 每 TBuf 32B 对齐 + GM 拷入小 tile 后所剩 <几十字节，极易溢出。若算不进，把阈值降到 86~88 之间（88 非平台 case，安全）。
4. dsteqr 全程审计：shift/dlartg/frac 等标量路径在 n≤24 可能被 f32 scratch“碰巧”带过，n 大后轨迹漂移放大，必须确认全 two-float。
5. 性能：代价 ~O(n³)，24→88 约 50~110×。若 n=24 现在 >50ms，n=88 会逼近超时；先裸跑计时。
6. batch（tc5）：批间循环复用 TBuf，勿重 Init。

## Q2：推荐 (a) GM workspace + UB 分列暂存

- **理由**：数值轨迹与已验证 M1D 完全一致——只是存储后端变化，不是算法变化，最符合单变量纪律。(b) 最危险：f32 三对角化把谱扰动 ~2⁻²⁴，近简并簇的 dsteqr 分裂/旋转轨迹重新发散，等于把 0.42% 退回 f32 量级；(d) 本质是性能优化，n=128 用不上，且 UB 仍放不下 Q 本体；(c) 只该作兜底。
- **风险**：工程量最大（三段全部改流式）；需确认 harness 给的 workspace ≥ 16n²（n=128 仅 256KB，通常没问题）。
- **建议落地顺序**：先发 Q1+Q3 把 n≤107 全绿（tc4/tc7/tc10/部分 tc5），tc1 的 GM 版作第二个提交，失败不伤存量分数；期间 tc1 走 (c) 保 0.5042。

## Q3：Vh_2f 可省，等价于 LAPACK 标准 in-place dsytrd 布局

反射子天然落在 A 下三角（uplo='L'），tau 存 scratch。可行性高，且：A 只读、Z 独立累加，比 LAPACK 原地 dorgtr 还少一个原地覆盖风险。约束：
- 反射子必须冻结：dsteqr 期间不得把 A 下三角当 scratch；进入 QL 前把 d/e 提前提取到 scratch。
- 隐式 1（v 对角不存）在回溯中显式恢复。
- 数值零变化前提：两浮点 rank-2/symv 的**累加顺序**与 chain_fix.py 完全一致（同一求和树），否则是新轨迹。
- 新上限 `16n²+24n+pad ≤ 188416 ⇒ n≤107`（108 写不下 scratch）；顺带把 tc5 的 n=100 也捞进来。

## Q4：可接受，加三条护栏

v8 代码与其 TBuf 列（零 diff）；阈值常量放共享 tiling 头；回归扫 n∈{1..107} + 4 个旧 tc 确认逐 bit 不变。注意中段边界：v8 现覆盖 n≤153，改成三段路由（M1D → Jacobi → return）后 tc1 落在 Jacobi 段而非 return 段。

## Q5：概率评估

反号驱动量 ≈ 每列轨迹相对扰动 O(n·2⁻⁴⁸)/gap；随机谱 gap ~ Ω(1/√n)，列级翻转概率不随 n 显著升高。n=24 的 0.42% 大概率集中在构造性近简并样例，而非 n 的函数。tc4/tc10/tc7 达 pr=1.0 概率估 **85~90%**，残余风险=移植 bug 与超时。建议 5 分钟前置实验：chain_fix.py 跑 n=50/64/88 对 np.linalg.eigh(f64)，统计列翻转数——为 0 则移植同轨迹即 pr=1.0，把不确定性消掉。

## 关键代码骨架

```cpp
GET_TILING_DATA(td, tiling);
const int64_t n = td->n;
auto M1D24 = [&]{ return 24LL*n*n + PAD + SCR <= EIGH_UB_USABLE; };   // Q1 阈值
auto M1D16 = [&]{ return 16LL*n*n + 24LL*n + PAD + SCR <= EIGH_UB_USABLE; }; // Q3 阈值

TPipe pipe;
if (n >= 2 && M1D24()) {
    pipe.InitBuffer(tA2f, uint32_t(8*n*n));
    pipe.InitBuffer(tZ2f, uint32_t(8*n*n));
    if (!M1D16()) pipe.InitBuffer(tV2f, uint32_t(8*n*n)); // Q3 合格则不分配
    pipe.InitBuffer(tScr, SCR);            // d,e,tau(two-float)+标量
    RunM1D(pipe, n, td->batch);            // 内层全部 n 驱动 + 尾 mask
} else if (n <= GM_MAX && td->wkspBytes >= 2*8LL*n*n + 512) {  // tc1 方案(a)
    GM_ADDR gA2f = workspace, gZ2f = workspace + Align512(8LL*n*n);
    pipe.InitBuffer(tPanel, 2*PW*n*8);     // UB 仅放 2~W 列工作面板
    pipe.InitBuffer(tScr, SCR);
    Tridiag_GM(gA2f, d, e, tau);           // 滚动列条 + 秩2对称更新
    DsteqrQL_GM(d, e, gZ2f);               // 每旋转经 UB 双列暂存(ping-pong)
    DorgtrBack_GM(gA2f, gZ2f);             // 反射子从 gA2f 下三角只读
} else if (n <= 153) {
    RunJacobiV8();                          // 原样零 diff
} else return;
```

**一句话**：n≤107 一步到位（in-place dsytrd 省掉 Vh），tc1 用 GM 方案跟进、期间 v8 兜底，tc2/tc8(n=512) 留给后续（GM 方案可扩展但串行 QL 时长与 workspace 容量需另行评估）。
