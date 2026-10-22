# verimode3 实例任务书 · VP-611

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W24:VP-606` eigh n=50,b=3 的 2% 反号与 deflation 阈值无关：审计 submit/code kernel 仅 dsteqr EPS_F=2^-53〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W24:eigh:vp-606-deflation-eps` 裁决=采信（info_gain=high）：仅 dsteqr EPS 2×/4× 偏离且低于 two-float 精度；放宽 1e-6 反号仍 0/50（VP-〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W24.json〕；`eigh:cpu-sim-vs-real-eps-threshold` CPU 仿真（n=50×batch=60 全 0 反号）不等于真机（平台 tc4 pr=0.9801 约 2% 反号），机制为 EPS/deflation 阈值〔Desktop/CANNJudge-总库/00-规范与钩子/工作流钩子.md〕
- **已排除（24h 内不要再试）**：`wave:W25:VP-611` ISCALE 非 n=50 2% 反号主因：LAPACK 原样常量(SSFMAX 2.2e153/SSFMIN 3e-123)在 f32-hi 域永不触发，输出〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:VP-612` n=50 b=3 uplo=0 本地 117 次 sim（12 族×3seed+22 配置+36 次 log 谱 seed）：真整列反号最多 1/150=0.6〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:lstsq:w25-e6-iscale` 裁决=驳回（info_gain=high）：ISCALE/DLASCL 两种形态 0% 改善（diagwide 57/450→57/450），f32 适配仅触发〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W25.json〕
- **未测**：（无命中）
- 库规模：224 卡 / 100 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-611
- **波次**：W25（W25 真机清单第二波（eigh 4 个零分 case 攻坚 + 墙值标定 + lstsq 性能收尾 → 10 并发））
- **标题**：E6 · eigh n=50 的 2% 反号：补 ISCALE/DLASCL 缩放段（LAPACK 原样）
- **待验证假设**：tc4/tc10（n=50,b=3）的 ~2% 反号来自 dsteqr 缺失 ISCALE/DLASCL 缩放段（VP-606 J1-D4 唯一未被排除的结构差异）；按 dsteqr.f L267-L290 + L516-L527 补回后，大动态范围输入下反号率下降，pr 从 0.9801/0.9804 到 1.0。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-611/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 从 work/lapack-src/dsteqr.f 抄出 ISCALE 段（ANORM / SSFMAX / SSFMIN / 缩放 / 回缩放），逐行标注 LAPACK 行号。
J2 产出变体：只加缩放段（≤70 行 diff，不改其它常量），语法编译 rc=0。
J3 本地 n=50 b=3 用 4 种分布（含大动态范围：SIM_A_DIST 可选值 + 自定义 diag 跨 1e-6..1e6）各 3 seed 跑，给反号率表（基线 vs 变体）。
J4 判定：任一分布上反号率下降 ≥50% → PASS 并产 submit-candidate；全 0 或上升 → FAIL 写死因。
J5 产 submit-candidate（目录落到 gate 可读位置）+ 期望 pr 判读表。
node_id=w25-e6-iscale。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
底：/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/safe128/
参考：/home/wzh/go/cannjudge/eigh/work/lapack-src/dsteqr.f
产出：/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V611-iscale/（4 文件齐全才能被 gate 提交）
语法编译（变体目录，勿改 submit/code）：
  source /home/wzh/go/ascend/cann/set_env.sh && A=$ASCEND_HOME_PATH
  g++ -std=c++17 -I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils -I<变体目录>/op_kernel -I<变体目录>/op_host -DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 -include $A/include/graph/c_types.h -g -O0 -fsyntax-only <变体目录>/op_kernel/linalg_eigh.cpp
本地数值（受控替换，必须回滚）：备份 submit/code 的 kernel → 换成变体 kernel → bash work/dstedc/sim/run.sh 50 3 U 5 → 立即还原并 md5 校验。
纪律：n>128 守卫不得改动；不改 host。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-611/` 与 `/tmp/vm3-VP-611-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 60 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-611/campaign.db --campaign VP-611`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-611/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-611/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-611/notes.md`（3~10 行：怎么测的、坑、复现命令）

## 六、result.json schema（`exploration` 是回灌契约，必填）

```json
{
  "vp": "VP-xx",
  "verdict": "PASS | FAIL | INCONCLUSIVE",
  "evidence": [
    "可复现的命令/数值/计数，每条一行"
  ],
  "artifacts": [
    "instances/VP-xx/xxx.json"
  ],
  "cost_tokens_est": 0,
  "notes": "",
  "submit_variant": "<可提交时必填：gate --variant 的目录名，如 W25-V620-baseline；不提交则留空>",
  "exploration": {
    "node_id": "<campaign>:<topic>，如 lstsq:vp-501-n200-opt（必填，L0 吸收用）",
    "parent": "<已有 node_id 或 root>",
    "status": "done | dead_end | uncertain",
    "summary": "≤300 字可复用结论（含关键数值/否定词）；L0 原样吸收为事实，也是次日 KB 卡",
    "card": "explore/lstsq/<node_id>.md（可选）"
  }
}
```

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-611-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
