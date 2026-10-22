# W17 回滚点（J4）

> 抓取时刻：2026-10-19T16:24:35.896925+08:00  
> 本文件只记录，不修改 `submit/code` 或 `work/`。

## 1. submit/code 关键文件 md5（回滚基准）

| 文件 | md5 |
|---|---|
| `CMakeLists.txt` | `1ea8331a492ed59d5f973da33e60906c` |
| `op_host/CMakeLists.txt` | `bb130b15e5403ee99d83f2d0f8b6b570` |
| `op_host/linalg_lstsq.cpp` | `eb40d9bb4a59c174cbe70e95f37d1930` |
| `op_kernel/CMakeLists.txt` | `abf4ab9daa8f97a9814e40b599823f47` |
| `op_kernel/linalg_lstsq.cpp` | `ef23678c78bb0d7e0d8643c78b452812` |
| `op_kernel/linalg_lstsq_tiling.h` | `1321bcab96929704570e7be9ea96e01b` |
| `op_kernel/tiling_key_linalg_lstsq.h` | `83c940bbd08364bd9704621a767e1534` |

**核验点**：`op_kernel/linalg_lstsq.cpp` = `ef23678c78bb0d7e0d8643c78b452812`（任务书期望 `ef23678c78bb0d7e0d8643c78b452812` ⇒ MATCH）

## 2. 基线 W16-V70（W17 全部变体的底）

- `work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp` md5 = `83202942a5b37746d3325166345a9bbe`
- V70 台账指纹：`7a042418c8154fbf`（pr = `1.000000,0.000000,0.750977,0,...,0.999583`）

## 3. W17 变体目录清单（本时刻快照）

| 变体目录 | 存在 | cpp md5 | 文件数 | 与 submit/code 的差异文件 |
|---|---|---|---|---|
| `work/W17-V73-colpivot` | YES | `110732631dcb519a0720f9a0cf2c7525` | 7 | op_kernel/linalg_lstsq.cpp differ |
| `work/W17-V74-iterrefine` | YES | `0f46941309126f8ba7be5ea85a0e357c` | 7 | op_kernel/linalg_lstsq.cpp differ |
| `work/W17-V76-colscale` | YES | `18f5487c17f7801f7ffb08ac479de523` | 7 | op_kernel/linalg_lstsq.cpp differ |
| `work/W17-V77-backsub` | YES | `304838129153a92cb67f058cb4a1839c` | 7 | op_kernel/linalg_lstsq.cpp differ |
| `work/W17-V78-reorth` | YES | `61c7cd2148badd69e560932b6ad16de8` | 7 | op_kernel/linalg_lstsq.cpp differ |
| `work/W17-V79-probe-sideband` | YES | `cdd629f6428053675515e9e4f987fdc0` | 7 | op_kernel/linalg_lstsq.cpp differ |

未创建 code 目录（本地分析类，无回滚对象）：

- `W17-V206-target (VP-206 本地分析，无 code 目录)`
- `W17-V208-calib (VP-208 本地分析，无 code 目录)`
- `W17-V209-mech-enum (VP-209 本地分析，无 code 目录)`

> 并发提示：VP-201/203/205/207 实例正在并行写上述变体目录，md5 可能在抓取后变化；
> 回滚以 `submit/code` 与 `W16-V70` 为基准，不以变体目录为准。

## 4. 只读快照与恢复方法

- 快照：`/tmp/vm3-VP-210-audit/submit-code-snapshot-20261019T1625.tar.gz`
- sha256：`a0967739b6523ce8ccbaa964bf61bb1642526a71758149775c277ef22858f5d9`
- 校验：`sha256sum <快照>` 与上值比对；`tar -tzf <快照>` 列出 7 个文件。
- 恢复（仅在 submit/code 被误改时，由人工执行；本实例不执行）：
```bash
cd /home/wzh/go/cannjudge/lstsq
tar -xzf /tmp/vm3-VP-210-audit/submit-code-snapshot-20261019T1625.tar.gz   # 覆盖 submit/code
md5sum submit/code/op_kernel/linalg_lstsq.cpp  # 期望 ef23678c78bb0d7e0d8643c78b452812
```

## 5. 不可回滚项（有意保留）

- `state/fp.db.json`：dry-run 的 `result_fp.py check` 会自动 `import_ledger` 写库；
  已用 `/tmp/vm3-VP-210-audit/fp.db.json.bak` 恢复，恢复后 md5 = `1c68a01c97355f298b04775e77f15da6`（与实验前 `1c68a01c97355f298b04775e77f15da6` 一致）。
- `state/queue.db`：dry-run 前后 `count/max_id = 154/154`，无新增；队列中 `id=154 (VP-207)` 为并行实例写入，未改动。
