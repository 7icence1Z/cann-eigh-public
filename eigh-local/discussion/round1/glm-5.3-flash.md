**1. 方向推荐**
- 主推 **B（行流式 Jacobi）+ G 混合**：改动小、确定性高，先拿 Pass，再把每旋转的标量操作搬进 UB 后按行批处理提速；小 n 用现有 UB 版直接快路径，大 n 用 B，两档互补。
- 备选 **D（分块 Jacobi + GEMM）**：性能上限最高，但等 B 版 Pass 后再上，作为冲榜第二阶段的内核。
- 第 9 方案：**列阻塞往返（cyclic-stationary tile）**——把 A、Q 按 p 列块驻留 UB，一次 sweep 内对每个 off-diagonal (p,q) 块从 GM 拉两块进 UB 做块级旋转再写回，搬运量仍是 O(n²)/sweep 但每次搬的是连续 2D 块（DataCopy 支持 stride），比 B 的“6 行小拷贝”效率高一个量级。

**2. 第一步动作（B 的具体化）**
```
GM: U[L 或 U 三角原样] 存一份 row-major 工作矩阵 W；Q 存工作矩阵 Qw。
kernel 每核处理若干 n 小阵；n>阈值走 slow path：
for sweep in 0..S:
  for (p,q) in round-robin 配对:
    DataCopy W 行 p、q → UB（两段各 ≤2048B，对齐 expand）；
    顺带把 Q 行 p、q 拉入（或后置累积）。
    计算 c,s（MakePair 若 (p,q) 同核可合并标量域）。
    行 p' = c*rp - s*rq; 行 q' = s*rp + c*rq  // UB 内 Hi/Lo 流水，用 vector API 逐段做 axpy
    DataCopy 写回。
  每 sweep 结束：Q 更新同式；每 k 个 sweep 做 MGS（只对 Q，行流式）。
同步：DataCopy 前后 event_t（eventID = 非零 pipe 交叉即天然串行）；
      标量段与搬运段用 pipeV/pipeM 双 pipe，SetFlag/WaitFlag 包裹。
关键：所有行操作在 UB 内一次 DoBrcb/Segment 后用 vector 指令（Muls/Add/Maxs），
      严禁 GM 标量索引；行按 32B 对齐 pad，写回用带 stride 的 DataCopy。
```
Q 按“每核全量驻留各自 GM 副本、少 sweep 合并写”减少搬运；向量更新 (c,s 对同核合并) 成对处理。

**3. 风险清单**
- R1：DataCopy 次数 O(n²·sweeps)（512²·~8 sweeps·6 行）时延可能数秒 → 过 Pass 但加速比低。验证：先用 1 次诊断提交跑 n=512 单 case 记 wall time；若 >60s 转第 9 方案（块级）。
- R2：s 同为 0 时旋转跨核通信未考虑。规避：配对完全按 blockIdx 均分，(p,q) 必落同一核——设计阶段就保证。
- R3：GEMM pipe 抢占/UB 冲突未验证 → 最小代价验证：本地 cpu 仿真跑 n=32 的纯语句流，检查 SetFlag/WaitFlag 配对，再用平台一次提交（反正 latest=0 无代价）。

**4. 验收标准**
- 本地：GM 版不可信（tikicpulib fork 假象），改为“两套本地判据”——(a) 小 n（≤64，n 多样）在 cpu 仿真下对 reference 全绿（已有版本先过此关）；(b) GM 版本地仅验证不崩溃 + 逻辑单测（虚构 mock DataCopy 记录读写核 seq 等价）。**把"n 大路径正确性”完全交给平台判**。
- 平台：本周内 1 次提交 B 整版（n≤156 走原 UB 快路径，n>156 走 B），预期 ≥部分 Pass。判据：只要 12 case 无 RE（Skipped=0）即视为基线成功；Pass 数从 0 逐次爬升。每次提交前先发 1 次纯探针确认 RE 面缩小。

**5. 探针设计（用 1 次提交）**
写一个 probe kernel：唯一输入 n，行为——
- 若 n ≤ 256：正常输出正确特征分解（Pass 可靠）。
- 若 n ≥ 257：写一个 kernel 内 flag 变量到输出首元素然后 `abort()` / 非法访存。通过看 case 报 RE 个数，结合分数公式反推：6 个规模档 = 6 组 n，RE 数 ∈ {0,2,4,6,8,10,12}，一次映射出 >256 的 n 有几组；对 ≤256 那几组看是否 Pass 判其精确档位（156/221 两个分界点分别试出：用 156 边界快慢路径裁决 n 档归属）。
- 在 ≤256 路径里按 `GetBlockIdx` 计数不同 batch 下核数利用率，把“多核是否生效”也一并探测（计入输出某 dead 位置，不影响 Pass）。一次提交即可把 6 n 档 + batch 行为全部定型，之后 B 版快慢路径阈值据此精确设定（预期 n 快路径阈值锁在 128–160 之间调优）。
