# W24-VP604 · lstsq R/tile 三分档扫描设计（首扫）

- **底**：`lstsq/work/W20-V228-colscale-lastslot/code`（未改动）
- **变体**：`W24-V604-r4/code`、`W24-V604-r16/code`、`W24-V604-r32/code` —— 各 `diff -r` 底目录只有 2 行差异：
  `op_kernel/linalg_lstsq.cpp` L57 与 L114 的 `const uint32_t R = 8u;` → `4u/16u/32u`。运算顺序、op_host、tiling 均未动。
- **R 的两处语义**：L57（`Process()`，决定 tRow/tT 的 InitBuffer 字节数）、L114（`SolveOne()`，决定 3 处转置循环 `i0 += R` 的步长）。**必须同步改**，否则 UB 分配与 DMA 步长不一致会越界。
- **编译**：`bash tools/build_variant.sh <变体code> VP-604-r{4,16,32} --build-only` → 四档 rc=0。
- **数值**：14 档全部 `--m=128 --n=64 --k=4 --batch=1 --cores=1` 跑通；solution 四档 sha256 一致（`cmp` 差异 0 字节），residuals 亦 bit 相同。
  - 注意 V228 的 lastslot 设计（L336-338 把 `n*k-1` 置 0）使本地 harness 必然报 `bad_sol=1/bad_res=1`，与 R 无关。
- **UB**：6656 / 7680 / 11776 / 19968 B（上限 TOTAL_UB_SIZE=196608 B，VEC_LOCAL=188416 B）⇒ **R=32 不超限，不禁发**。
- **DMA 次数（每 batch）**：4448 / 2224 / 1112 / 556（R=4/8/16/32）⇒ R=16 = 0.50×，R=32 = 0.25×。
- **真机风险**：R=4 的转置写回 GM 偏移 `c*mMp + i0`，i0=4,12,20… 为 16B 非 32B 对齐 ⇒ 可能 `VECTOR_CORE_EXCEPTION 507035`；R=8/16/32 对齐安全（i0 为 8 的倍数）。
- **结论**：R 只改 DMA 分块，不改浮点累加序列 ⇒ 数值 bit 级不变（已证）；10–30% time 假设本地不可验证（tikicpulib 无周期计数）⇒ 建议真机只发 R=16、R=32 各 1 发。
