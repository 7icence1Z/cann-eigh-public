# eigh 攻关进展快报（2026-10-11 15:00）

> 详见：`/home/wzh/go/cannjudge/eigh/discussion/PROGRESS-20261011.md`（完整工作记录）

## 今日核心突破

**1. 平台一致性指标（pr）从 4% → 44-73%（15-60 倍提升）**
- 根因修复：把"GM 标量逐元素访问"全部改为 `DataCopyPad` 批量搬运（读 A / 写 w / 写 V）
- 同时修正：V 输出方向（Q 直拷）、保护阈值（n≤153）、跨迭代事件同步

**2. 反推出平台评分结构模型（M3）**
- 通过 3 组对照实验（λ置零 / V=单位阵 / 收敛增强）确定：`pr = λ通过率 × QΛQᵀ一致性逐元素通过率`
- 当前瓶颈：**Q 的累积数值精度**（40-55% 元素的一致性残差超标）

**3. 已排除的假设（实验驱动）**
- ✗ 收敛不足（maxSweeps 100→400 零差异）
- ✗ sqrt 精度（牛顿精化几乎零效果）
- ✓ 锁定方向：MGS+Rayleigh 商重算结构化自洽（v8 提交中）

## 平台战绩
- 提交记录：12 次（全 WA，无 RE——保护机制生效，12 case 全量可测）
- 榜单窗口：第 3 名 22.95 分；Pass 即 ~13 分；我们距 Pass 还差"最后一公里"（一致性达标）

## 多模型工作（用户要求的探索树+模式三）
- **第一轮讨论**：8 个模型完成（v4.1/glm/haiku/luna/sonnet/sol/minimax/kimi），共识=先修正确性再提速
- **批评者池第一轮**：7 个模型已派发（审查诊断链与 v8 方案）
- 原始输出：`discussion/round1/`、`discussion/critique1/`

## 通道状态备忘
- ✅ opencode go 池：claude-haiku-5-5 / glm-5.3-flash / gpt-6-luna / deepseek-v4.1-flash 等全通
- ⚠️ zen 主池欠费 402（gpt-6.1-sol / claude-sonnet-5-5 原通道不可用，已用 gpt-5.6-sol / sonnet-5-5 经 chatanywhere 替代）
- ⚠️ ISP 住宅通道限流恢复中（明天注意：**勿做密集探测**，本次因密集 curl 触发）
- ⏸ GPT 网页版：浏览器通道受阻（chatgpt.com 对现有出口连接被切）；Claude 网页版：Cloudflare Turnstile + 无账号
- 📌 待用户决策：zen 充值（恢复 sol/sonnet 原版通道）？Claude 账号？

## 下一步（今晚）
1. v8 结果判定（若成功→Pass 冲刺；若失败→多核对照实验）
2. 批评轮结果回收
3. 通过后进入性能优化（分块/向量化/多核）
