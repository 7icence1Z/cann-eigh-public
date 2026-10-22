# VP-604 · lstsq R/tile 首次扫描设计（3 档变体）

1. **怎么测**：审计 `W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp`，R 只有两处（L57 控 UB 分配、L114 控 DMA 步长）；复制 code 到 `W24-V604-rtile/W24-V604-r{4,16,32}/code` 后只改这两行的 `8u`。用 `tools/build_variant.sh … --build-only` 验编译 rc=0；再跑 `--m=128 --n=64 --k=4 --batch=1 --cores=1`。
2. **坑 1（最关键）**：官方 harness `cpu_sim_main.cpp` **不落 solution**，只有 `|Δ|≤1e-4` 判等。要 bit 级对比必须自建 dump：把 `cpu_sim_main.cpp` 复制到 `/tmp/vm3-VP-604-dump/main_dump.cpp`，在 `const bool ok = …` 前插 21 行，用 `DUMP_SOL_PATH/DUMP_GOLD_PATH/DUMP_RES_PATH` 环境变量导出（diff 见 `evidence/J3-main_dump.diff`）。**不要改共享的 cpu_sim_main.cpp**。
3. **坑 2**：V228 是 "colscale-lastslot" 变体，L336-338 故意把 `n*k-1` 槽置 0 ⇒ 本地 harness **必然** `bad_sol=1 / bad_res=1`（唯一索引 = n*k-1）。这与 R 无关，四档诊断数值逐位相同（margin 9815.568 / 245.872）。判 J3 只看「编译 rc=0 + solution bit 差异=0」，不看 bad_sol。
4. **坑 3**：`build_variant.sh` 的输出目录由 VP id 决定 ⇒ 四档必须用不同 VP id（`VP-604-base/r4/r16/r32`），否则互相覆盖。
5. **结果**：四档 solution sha256 全部 `1c3c1838…6086`（`cmp` 差异 0 字节），residuals 亦 bit 相同；额外 shape m=100/n=32/k=2/batch=2（覆盖尾部块）同样一致。
6. **UB**：6656/7680/11776/19968 B（上限 196608 B）⇒ R=32 无需禁发；DMA 次数 4448/2224/1112/556，R=32 = 基线的 0.25×。
7. **风险**：R=4 的转置写回偏移 `c*mMp + i0` 中 i0=4,12,… ⇒ 16B 非 32B 对齐，真机可能 507035；R=8/16/32 对齐安全。
8. **真机建议**：只发 R=16 与 R=32 各 1 发（预期 −10~−25% / −15~−37.5%，参数 f=0.2~0.5）；R=4 仅作对照，预期负收益 + 对齐风险。
9. **复现**：`bash tools/build_variant.sh <code> VP-604-r32 --build-only` → `bash tools/build_variant.sh <code> VP-604-r32 --m=128 --n=64 --k=4 --batch=1 --cores=1 --retries=1` → `python3 evidence/J3-cmp.py` / `python3 evidence/J4-ub_dma.py`。
