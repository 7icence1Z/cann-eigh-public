# W25-V620-baseline · 回滚候选清单（本实例未提交；唯一写者 submit/worker.py 执行）

- **variant 名**：`W25-V620-baseline`
- **目录（提交面 4 文件）**：
  `/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V620-baseline/`
  - `op_host/linalg_eigh.cpp`            3671 B  md5 `e20c9f6f1c6f6497ac788c5c7ad7b804`
  - `op_kernel/linalg_eigh.cpp`        149137 B  md5 `ac1924d79937b0963fdf7614587f1271`
  - `op_kernel/linalg_eigh_tiling.h`      779 B  md5 `8c14766a0b008ba7f979b97b31a20237`
  - `op_kernel/tiling_key_linalg_eigh.h`  320 B  md5 `c6c571dd0ab2d307eeca93a2df4fa32b`
- **基底来源**：`variants/safe128/`（4/4 逐文件 md5 相同）＝ 01:53 基态（pr 0.6566 / 整批 ≈371 s）
- **交叉印证 sha256**：`op_kernel` = `6bc4666e53f71c0beb956ede08f046252e493b46d350bdec9a4a46592ec1da72`，
  与 `work/W24-V610-rowdma/SHA256SUMS` 中标注为「基底 safe128」的 kernel sha256 逐字符相同；
  `op_host` = `832b5b87…`、`op_kernel/linalg_eigh_tiling.h` = `a0a96b0a…` 亦与 rowdma 目录中该基底同值。
- **★ 与当前 `submit/code` 的关系**：不同（3/4 文件 md5 不同）。`submit/code` 已于 2026-10-20 09:18/09:42
  被 `[N200OPT]` 变体覆盖（kernel md5 `936c99bc07bfcf0d9e929e7e260d529c`，166024 B，mtime 10-20 09:42:42；
  host 4351 B mtime 09:18:27），该变体已在真机 12/12 Fail（cann-kb `eigh:n200-gm-and-tile-opt-12-fail`）。
  ⇒ **回滚不得用 `--variant baseline`（该名指向 `submit/code`）**，必须用 `--variant W25-V620-baseline`。
- **本地门**：`bash <本目录 check_build.sh>` → `kernel 语法 OK` / `host 语法 OK` / `build_rc=0`；
  `work/nightly/tools/compliance_check.py` → 规则1=0 规则2=0 规则3=0，可提交。
- **提交方式（由 worker 执行，本实例不调）**：
  `bash /home/wzh/go/cannjudge/eigh/tools/submit_gate.sh --variant W25-V620-baseline --yes [--poll]`
- **回滚判据**：见 `JUDGE-TABLE.md`。
