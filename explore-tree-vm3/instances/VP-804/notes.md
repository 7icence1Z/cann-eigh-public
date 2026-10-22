# VP-804 · W35 末位 ULP 扫描：nk-1 位模式 -2 ULP

- **怎么做**：`cp -r work/W32-V712-nonzero-clear/code work/W35-VP-804-ulpm2/code`，用 python 按 1-based 行号断言（404 反缩放、405/406 `}`、407 `[W29-V708]` 注释）后把任务书 snippet **逐字**插到第 406 行之后（反缩放之后、DataCopyPad 之前）。diff = 1 hunk / +15 行 / 0 删除（见 `evidence/variant.diff`）。
- **本地跑**：`bash ~/go/verimode3/tools/build_variant.sh .../W35-VP-804-ulpm2/code VP-804 --m=64 --n=16 --k=1 --batch=1`（rc=0，PASS）；`--m=64 --n=64 --k=8 --batch=1`（rc=0，PASS，sol_worst_rel=2.978e-04 margin=0.207）。日志 `evidence/run-64x16x1.log` / `run-64x64x8.log`。
- **坑 1（关键）**：harness 在 PASS 时不打印 solution 明细，**看不出偏移是否生效**；且本地阈值吸收 ±几 ULP（6.1e-07、3e-04 量级），干净跑 PASS 不代表探针生效。bits 只能靠 debug 副本：`/tmp/vm3-VP-804-dbg/code` 里多存 `__orig` 并 `AscendC::PRINTF("[VP804dbg] i=%d bits_orig=%u bits_new=%u\n", ...)`，实测 `i=15 1105522260→1105522258`、`i=511 1115352155→1115352153`，bits 差均 =2（`evidence/ulp-run.log`）。
- **坑 2**：`AscendC::PRINTF` 只稳妥支持整数格式，float 打印别用（会把值截断成 int）；decimal 由 bits 在 python 里还原即可（float32 位模式↔double 精确）。
- **坑 3**：判据写「diff ≤8 行」但任务书 snippet 自身 15 行（含 1 空行）——按「照这个跑（逐字插入）」执行，未压缩改写，行数在 `evidence/ulp-report.txt` 末段如实标注。
- **复现**：`bash ~/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-804-ulpm2/code VP-804 --m=64 --n=64 --k=8 --batch=1`；bits 复现用 `/tmp/vm3-VP-804-dbg/code` + `VP-804dbg`。
- **未测**：真机 gate 的「9 崩组恢复 + c0 pr 从 1.0 掉落」——本地 CPU sim 无 case 数据集，需 `submit/worker.py` 串行提交 `W35-VP-804-ulpm2`。
