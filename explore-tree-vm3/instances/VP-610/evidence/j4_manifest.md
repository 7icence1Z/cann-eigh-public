# W24-V610-rowdma · 提交清单（本实例未提交；由 submit/worker.py 串行执行）

- 基底：`work/m4-compute-apply-20261016/cannlab-kit/variants/safe128`（无 gm-ub-cache）
  - op_kernel sha256 = 6bc4666e53f7...（2911 行）
- 变体：本目录 `code/`
  - op_kernel/linalg_eigh.cpp（2911 → 2935 行，+54/-0 变更行）
  - op_host/linalg_eigh.cpp（与基底逐字节相同）
- 提交方式：以 `code/` 整体替换 `submit/code/`（4 文件面：op_kernel/linalg_eigh.cpp、
  op_kernel/linalg_eigh_tiling.h、op_kernel/tiling_key_linalg_eigh.h、op_host/linalg_eigh.cpp）
- 回滚：把 `submit/code` 恢复为 `submit_backup_orig`/`variants/safe128`（本实例未改动 submit/）
- 本地门：`bash check_build.sh` → rc=0；CPU 域 dump 对比 4/4 bit 级一致
- 判读：见 `JUDGE-TABLE.md`
