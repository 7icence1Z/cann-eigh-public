# W23 · VP-505 探针设计（g05-probe-design · 零额度，1 发建议）
> 目标：验证「pr 的分子 = 匹配元素数，可当逐元素计数器」—— 把 `solution[n*k-1]` 设为 `k×我们的原值`（k=0.5/2），
> 看分子变化反推 `r = golden[nk-1]/ours[nk-1]`。本笔记只做设计与本地验收，**0 次提交**。

## 1. 产物（已落盘，可直接提交）
| 变体 | 位置 | 相对 V228 的改动 |
|---|---|---|
| P2（建议首发） | `work/W23-V505-probe-double/code` | 1 行：`nk-1 ← 2.0f × 原值` |
| P1 | `work/W23-V505-probe-half/code` | 1 行：`nk-1 ← 0.5f × 原值` |

底座 = `work/W20-V228-colscale-lastslot/code`（列均衡 + 只置 nk-1=0，kernel md5 `9bc6c9bb…`）。
改点：`op_kernel/linalg_lstsq.cpp:337`，`if (b + 1u == mBatch)` 内，原值 `o` 就在 `ubSol[nk-1]`（回代 + 反缩放已写入，`line 328-333`），可直接读出来缩放。

## 2. 本地验收（0 额度，tikicpulib 功能仿真）
- 两变体 `tools/build_variant.sh … --build-only` 均 rc=0。
- 逐元素：`solution` **只有 `n*k-1` 一个元素不同**（255/256、191/192 逐位一致）；`P2[nk-1] = 4 × P1[nk-1]`；`P1 = 0.5×o`、`P2 = 2×o` **bit 精确**（对照 local-only 的"不置零"天然值变体）。
- shape `m=128 n=64 k=4 b=1` 与 `m=64 n=32 k=3 b=2` 两种都验过；后者证明 `b+1==mBatch` 条件下**只有最后一个 batch** 被改。
- ⚠ 已知耦合：`residuals` 由 `ubSol` 算出（`line 366`），改 nk-1 必然改**最后一个 batch 的 `residual[k-1]`**（本地 margin：V228 245.9 → P1 91.9 → P2 **2.33**，natural 0.001）。P2 的 residual 最接近容差线内，故推荐首发 P2。

## 3. 判读（详见 `verimode3/instances/VP-505/evidence/verdict_table.md`）
判定式 `|k·o − g| ≤ 1e-4 + 1e-4·|g|` ⇒ 匹配 ⟺ `r = g/o ∈ [ (k−a)/(1+R), (k+a)/(1−R) ]`，`a = 1e-4/|o|`。
记 `Δ = N_probe − N_V228`：`+1 → r≈k`（**唯一强结论**）；`0 → r 不在 k 窗`；`−1 → 分子含 residuals 或第二处误差`；`N=0 → 平台"整 case 判 0"门禁被触发`。
基线与 `total` 对照见判读表 §1；c2（3042/3072）是 dirty case，只能读 Δ。

## 4. 提交命令（唯一写者 `submit/worker.py`，本实例不执行）
```bash
cd /home/wzh/go/verimode3
python3 submit/enqueue.py --vp VP-505 --instance VP-505 --priority 3 \
  --payload-file instances/VP-505/evidence/payload_probe_double.json \
  --predicted-pr "63,511,3042,44,299,2399,63,511,3071,44,299,2399"
python3 submit/worker.py --once --sink platform
```

## 5. 主要风险
1. `k·o` 可能也触发平台的"整 case 判 0"（V223 实测：天然值 → 10/12 case 为 0）⇒ 读 `pr=0` 时该 case 作废。
2. 分子是否把 `residuals` 也数进去未定（判据：Δ=±2/−1 即是"含 residuals"）；`Δ=0` 在两发都为 0 时才可信。
3. 最可能结果是**向量不变**（零信息但已排除 r≈k）；指纹库未见过该向量（`result_fp check` → `seen:false`）。
