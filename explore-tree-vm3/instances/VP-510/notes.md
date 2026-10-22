# VP-510 · g10-sgels-f32 · notes

**判定：假设「平台 golden = 纯 f32 LAPACK sgels」在 J3 判据下被否证（hypothesis REFUTED）；
判据流程 J1–J5 全部执行完毕（verdict PASS）。**

一句话：scipy 的 f32 `sgels` 确实是单精度（J1 成立），但把当前 kernel 顺序朴素化
（K1 = 朴素 f32 LAPACK 序 / K2 = 只去 ss·vtv 补偿 / K1b = LAPACK 式回代 / K1c = LAPACK
snrm2+dlapy2）**没有一条比现状 K0 更接近 sgels**：cond=1e2 时 K0 失配 143/19179，K1 493、
K2 305、K1b 500、K1c 465；6/6 个 shape 的赢家都是 K0（cond=1e3 是 4/6）。所以按任务书 J3
的字面判据（"K1 在多数 shape 上 bad=0 或只有 nk-1 一个 bad，且优于 K0"）假设不成立。

---

## 0. 环境与口径

- Python: `/home/wzh/go/venv-w23/bin/python`（numpy 2.5.4 / scipy 1.18.1）。
- 6 组 shape 沿用 VP-503：S1_t64(64,4,4,4) / S2_t512(128,16,2,16) / S3_t3072(512,256,4,3) /
  S4_t45(45,5,3,3) / S5_t300(100,10,10,3) / S6_t2400(256,20,10,12)；seed ∈ {1, 20261017, 42}。
- 数据构造与 `lstsq/local/numpy_ref.py::make_matrix` 同构（A = (Q1·diag(logspace))·Q2ᵀ，
  B ~ N(0,1)），随后整体 cast 到 **float32**（算子输入 dtype）。
- 主实验 cond=1e3（任务书要求），**另加 cond=1e2 敏感性**（见 §4：1e3 下所有链大面积超差，
  判据分辨率不足）。
- 容差按 harness 契约 `tol = 1e-4 + 1e-4·|golden|`，不用相对误差做阈值。
- 规模：18 case × 123 batch = **19179** 个 solution 元素。

## 1. J1 — f32 sgels golden 与单精度确认（成立）

`evidence/gen_golden.py`（→ `golden_cond1e3.json` / `golden_cond1e2.json`）：

| 检查 | 结果 |
|---|---|
| `scipy.linalg.lapack.sgels(A_f32, B_f32, trans='N')` 返回 x 的 dtype | **float32**（`sgels_output_dtype_float32 = true`） |
| `scipy.linalg.lapack.sgels` 的 dtype 语义 | 该 wrapper 只对应 LAPACK **s**gels；传 float64 会被静默降级（`dgels` 是另一个 wrapper），因此"dtype=float32"不是包装层的偶然 |
| 与手工链 `sgeqrf → sormqr('L','T') → strtrs('U','N','N')`（全 f32）对拍 | **9975/19179 元素逐位相同**；S1/S2/S4/S5/S6 **全部逐位**（max abs diff = 0）；仅 S3_t3072(512×256) 因 blocked 分块不同 max abs diff 5.07e-2 |
| 对照：f64 `dgels` 与 f32 `sgels` | 非逐位 19144/19179，max rel 0.727 → f32/f64 golden 是两个不同的东西（**VP-501/503 的 f64 参照确实不能用于判定平台 golden**） |

> 结论：J1 成立。golden 是"LAPACK 单精度 sgels"的真实输出，可直接作为本 VP 的参照。

## 2. J2 — 四条 f32 链（`evidence/compare_sgels.cpp`）

所有链都用 kernel 的列主序工作区布局（stride `mp = alignUp8(m)`）与 kernel 的列式回代，
与 `submit/code/op_kernel/linalg_lstsq.cpp` 一一对应：

| 变体 | 定义 | 对应 kernel 位置 |
|---|---|---|
| **K0** | 当前 kernel 顺序：非单位化 Householder `v`（v0=a0-α）、`beta = 2/vtv`、ss/vtv/w 全走 TwoSum、列式回代 | L175–255 / L259–279 |
| **K1** | 朴素 LAPACK 序：dlarfg `tau` 形式（v[0]=1 隐含、x 被 dscal）、普通 f32 `sdot` 累加、逐列 saxpy、不补偿 | 待移植（J4） |
| **K2** | 中间档：K0 的 v/beta 形式，仅 ss/vtv 去补偿（w 仍 TwoSum） | 任务书 K2 |
| **K1b** | K1 的 QR + **LAPACK strtrs 式行回代**（诊断回代顺序的影响） | 诊断 |
| **K1c** | K1b 但 norm 用 LAPACK 自己的 **snrm2（scaled 累积）+ dlapy2** | 诊断（排除"复刻不忠实"） |

运行：`compare_sgels cases.txt compare.json --cond=1e3 [--dump-dir=…]`。

## 3. J3 — 判定（假设否证）

`evidence/match_table_cond1e2.md`、`match_table_cond1e3.md`（由 `analyze.py` 生成）：

**cond=1e2（分辨率足够）**

| 变体 | 失配 / 总数 | nk-1 margin 中位/最大 | max abs diff | 仅 nk-1 超差的 batch |
|---|---|---|---|---|
| **K0** | **143 / 19179 (0.75%)** | 0.03 / 1.46 | 9.56e-4 | 3 |
| K1 | 493 / 19179 (2.57%) | 0.05 / 2.68 | 2.42e-3 | 5 |
| K2 | 305 / 19179 (1.59%) | 0.03 / 3.53 | 1.94e-3 | 3 |
| K1b | 500 / 19179 (2.61%) | 0.05 / 2.68 | 2.46e-3 | 5 |
| K1c | 465 / 19179 (2.43%) | 0.05 / 2.69 | 1.75e-3 | 3 |

- 逐 shape 赢家：**K0 6/6**；`K1 < K0` 的 shape：**0/6**；K1 bad==0 的 shape：1/6（仅 S4_t45，135 元素）。
- **cond=1e3**（主实验）：K0 3080、K1 5785、K2 4272、K1b 5791、K1c 5778；逐 shape 赢家 K0 4/6、
  K1 1/6、K1c 1/6；`K1 < K0` 1/6。方向与 1e2 一致，只是所有链大面积超差后统计噪声更大。
- **nk-1 并没有在 K1 下变好**：K1 的 nk-1 margin 中位 0.05 vs K0 的 0.03；cond=1e3 下 K1 21.77 vs
  K0 31.47 的"最大"也只是单个 batch 的偶然。

⇒ 三档朴素化（含真正 LAPACK 的 snrm2/dlapy2 版本）**全部劣于现状**，J3 判据不成立，**假设否证**。

## 4. 为什么"bad 数"会把这件事判反 —— 关键机制诊断

这是本 VP 最重要的方法论结论（`diag_accuracy.py` / `diag_family.py`）：

1. **回代顺序不是原因。** `sgeqrf + sormqr + 列式回代` 与 `sgels` 只差 **6.3e-7** 相对（S1 实测），
   而 K1 与 `sgeqrf+sormqr+列式回代` 差 **6.19e-5** 相对 ⇒ K1 与 sgels 的全部差异来自 **QR 部分**；
   K1b（改成 LAPACK 行回代）与 K1 几乎同分（500 vs 493），进一步确认。
2. **snrm2 也不是主因。** 把 norm 换成 LAPACK 的 scaled snrm2 + dlapy2（K1c）只把失配从 493 降到 465
   （−6%），量级不变。
3. **K0 之所以"更接近"，是因为它更准，不是因为它是 golden。** 对 f64 `dgels`（高精度参照，仅诊断用）：
   K0 的 median 相对偏差 **1.06e-4**、bad 73/19179；K1 **2.78e-4**、bad 433；K1c 2.60e-4、bad 429。
   K0 对 sgels(1.72e-4) 与对 f64(1.06e-4) 的距离处于同一量级 —— 即 **sgels 自身的 f32 误差就是 1e-4 量级**，
   任何"更精确"的链都会自动显得离它更近。因此"K0 的 bad 更少"**不能**证明平台 golden 是 K0 系，
   同理"K1 的 bad 更多"也不等于平台 golden 不是 f32。
4. **没有任何朴素 f32 链能与 sgels 做到"逐位近乎一致"**（最好的 K1c 仍有 3.4e-4 相对的中位偏差，
   是 K1c 与 f64 距离的 1.32 倍）。也就是说，即使平台 golden 就是 LAPACK sgels，kernel 侧的"朴素化"
   也无法复现它——LAPACK 的具体分块/累加细节在 AscendC 标量路径上不可复现。这与平台真机事实
   （V228 只剩 nk-1 一个元素不匹配）不相容：本地 K0 对 sgels 在 cond=1e2 就有 0.75%、cond=1e3 有 16%
   的元素超差，除非平台 case 的 cond 远低于 100（约 ≤10）——那种情况下所有链都几乎精确，
   实验本身也就无法区分假设真假。

**因此本 VP 的正确读法是**：f32 sgels 实验**不能**证实"平台 golden = sgels"；要判定必须拿到平台
真实 case 的 (m,n,k,batch,cond)，或直接在平台上比对"朴素化后是否变好"。本次本地数据给出的
唯一稳健结论是：**朴素化会让离 sgels 的距离变大（2.0×~3.5× 失配元素），而不是变小**。

## 5. J4 — 最小移植补丁（条件产物，**不采用**）

假设成立时应对 kernel 做的最小改动 = 把 `tsum_add` 从 ss / vtv / w 三处累加中移除，
改普通 f32 顺序（保留 kernel 的 v/beta 形式与列式回代，即 K1/K2 的累加部分）。

- 变体目录：`work/W23-V510-sgels/code`（从 `submit/code` 复制，md5 基线 `ef23678c…`）。
- 补丁：`evidence/patch_minimal_plain_f32.diff`（3 hunks，对应 `linalg_lstsq.cpp`
  **L183–188（ss）、L191–197（vtv）、L212–216 与 L233–237（w，两处同文本）**；`tsum_add` 定义与
  残差累加 L316–321 保留不动）。
- **采用状态：NOT ADOPTED** —— J3 显示它使失配元素从 143 → 465~500（cond=1e2），方向相反。

## 6. J5 — 编译与仿真

- `bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V510-sgels/code VP-510 --build-only`
  → **rc=0**（`evidence/build.log`）。
- 仿真一个 shape：`--m=32 --n=16 --k=4 --batch=4 --cores=4` → `[summary] PASS`，
  `sol_worst_rel=5.875e-05 margin=0.094 bad_sol=0`，4 核 `exit success`（`evidence/sim_m32_n16_k4_b4.log`）。
- 注意：仿真 harness 的参照是它自带的 numpy 风格 golden，**只用于验证补丁能编译/运行/不退化为
  明显错误**，不作为本 VP 的 golden 判定证据。

## 7. 复现

```bash
PY=/home/wzh/go/venv-w23/bin/python
E=/home/wzh/go/verimode3/instances/VP-510/evidence
# 1) golden（f32 sgels + 单精度确认）
$PY $E/gen_golden.py --cond 1e3 --outdir /tmp/vm3-VP-510-data
$PY $E/gen_golden.py --cond 1e2 --outdir /tmp/vm3-VP-510-data-c1e2
# 2) 四条/五条链对比
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra $E/compare_sgels.cpp -o /tmp/vm3-VP-510-compare
/tmp/vm3-VP-510-compare /tmp/vm3-VP-510-data/cases.txt /tmp/vm3-VP-510-data/compare.json --cond=1e3
/tmp/vm3-VP-510-compare /tmp/vm3-VP-510-data-c1e2/cases.txt /tmp/vm3-VP-510-data-c1e2/compare.json --cond=1e2 --dump-dir=/tmp/vm3-VP-510-dump
# 3) 表与判定输入
$PY $E/analyze.py --in /tmp/vm3-VP-510-data/compare.json --cond 1e3 --md $E/match_table_cond1e3.md --json $E/match_table_cond1e3.json
$PY $E/analyze.py --in /tmp/vm3-VP-510-data-c1e2/compare.json --cond 1e2 --md $E/match_table_cond1e2.md --json $E/match_table_cond1e2.json
# 4) 机制诊断
$PY $E/diag_accuracy.py --data /tmp/vm3-VP-510-data-c1e2 --dump /tmp/vm3-VP-510-dump
$PY $E/diag_family.py   --data /tmp/vm3-VP-510-data-c1e2 --dump /tmp/vm3-VP-510-dump
# 5) 补丁编译/仿真
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V510-sgels/code VP-510 --build-only
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V510-sgels/code VP-510 --m=32 --n=16 --k=4 --batch=4 --cores=4
```

## 8. 未决 / 风险

- **平台 case 真实参数未知**（m/n/k/batch/cond/seed）。本 VP 的 S 表来自 VP-503 的推断 shape，
  数据由 numpy 生成，与平台测试向量无关；平台真机"只剩 nk-1"这一事实无法在本地复现。
- K1 与 sgels 仍有 6e-5 相对的系统差（QR 部分），来源未定位到单一因素（snrm2 只解释 6%）。
  对"平台 golden 是否 sgels"的判定没有影响（K1c 已排除 norm 复刻不忠实这一可能）。
- 若后续要在平台上验证：把 `work/W23-V510-sgels/code` 直接提交即可（补丁已编译通过），
  预期（按本地数据）非 nk-1 元素会变差，与 VP-510 任务书里"two-float 全链变差"的方向一致。
