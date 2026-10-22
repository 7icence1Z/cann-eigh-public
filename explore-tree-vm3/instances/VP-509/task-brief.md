# verimode3 实例任务书 · VP-509

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是产出「真机值搜索」方案与 4 个可提交变体。

## 一、验证点
- **ID**：VP-509 · 节点 `g09-value-search`
- **假设**：平台 pr 的分子 = 匹配元素数，是唯一可用的 oracle；对 solution[nk-1] 做分级缩放（0.5/0.9/1.1/2.0 × 原值），可从分子变化反推 golden/our 的比值区间；若某档使某 case 的 pr=1，则该 case 直接 Pass。
- **底**：`/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code`（列均衡 + 置 nk-1=0）。把「置 0」改为「原值 × 系数」，系数做成编译期常量 `constexpr float kLastScale = 0.9f;` 便于逐档改。

## 二、判据
```
J1 建 4 个变体目录：work/W23-V509-s050 / s090 / s110 / s200（各从 V228 复制，仅改 1 行 + 1 常量）。
J2 每个变体本地编译 rc=0；仿真 m=128 n=64 k=4 batch=1 与 m=64 n=32 k=4 batch=1，
   确认：除 nk-1 外所有元素与「V228-去置0」逐位相同，且 nk-1 = 系数 × 原值（bit 级验证）。
J3 写判读表：对每个 case 的分子变化（相对 V220 的 total-1 基线）给出三分支解释：
   分子=total → 该 case 命中（golden≈系数×our）；分子=total-1 → 仍未命中；分子<=total-2 → 原值本在容差边界。
J4 给出提交顺序建议（先发哪两档、每档预期信息量与失败排除什么），并列出「若 4 档全不命中」的下一步（改用加法偏移 ±1e-3/±1e-2，或转 VP-508 全链 two-float）。
J1-J4 → PASS。node_id=g09-value-search。
```

## 三、执行入口
```
底：/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code
新：work/W23-V509-s{050,090,110,200}/code（各 4 文件）
编译/仿真：bash /home/wzh/go/verimode3/tools/build_variant.sh <dir>/code VP-509 --build-only（每个都跑）
合规：python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py <dir>/code
```

## 四、纪律
1. 不提交平台（主控统一提交）。
2. 只写实例目录、/tmp/vm3-VP-509-*、work/W23-V509-*/。
3. 每完成一条判据先落 result.json。
4. 预算 30 分钟。

## 五、产物
instances/VP-509/result.json + evidence/（diff、build.log、sim 日志、判读表）+ notes.md。
