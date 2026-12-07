# lstsq/work — 提交候选与实验版本

> 每个目录都是一份**可直接上交的四文件**（`op_host/` + `op_kernel/` + 两个 `CMakeLists.txt`）。
> 命名规则 `W<周>-V<序号>-<主题>`；目录内 `NOTE.md` 记录改动/判读/回滚。

| 目录 | 一句话 | 基线 | kernel md5 | 线上成绩 |
|:--|:--|:--|:--|:--|
| `W21-V245-sanitize` | 删 7 处 PRINTF + 加 UB 容量守卫（失败归档） | `best-submit-1of12` | `1c46e7be…` | **Runtime Error，禁止提交** |
| `W26-V621-clean` | V603/Axpy + 同一套清洗改动（失败归档） | `W24-V603-vecaxpy` | — | **Runtime Error，禁止提交** |
| `W26-V623-noprintf` | V603/Axpy 只删 PRINTF（判别归档） | `W24-V603-vecaxpy` | — | **Runtime Error，禁止提交** |

> **当前可用基线**：`W24-V603-vecaxpy`（线上 latest `6ad71ec9…`，pr 均分 0.9919）。上面三份清洗/判别版本只保留实验依据，不得作为平台提交源。

## W21-V245-sanitize（2026-10-20）

**基线**：`../best-submit-1of12/`，kernel md5 `26eafbb04b04ce1da6d6ed77b50bbab5`，352 行

**改动 1**：删 7 处 `AscendC::PRINTF`（原 L84-86 / 94 / 96 / 148 / 173 / 257 / 290）
- 队规 5 要求提交版不含 PRINTF；真机 print 会污染测时。
- 与 `trial-ledger` 第十轮「删净 7 处」的记录不一致 ⇒ 归档副本可能是清理前快照，**提交前核 md5**。

**改动 2**：加 UB 容量守卫（原版**一条都没有**）

```cpp
const uint32_t needRow = rowAlloc * sizeof(float) + 32u;   // 与 InitBuffer 同式
const uint32_t needT   = tAlloc   * sizeof(float) + 32u;
const uint32_t needCol = mMp      * sizeof(float) + 32u;
const uint32_t needSol = (mN * mK + 7u) / 8u * 32u + 32u;
const uint64_t needAll = needRow + needT + needCol*4u + needSol;
if (needAll > (uint64_t)LSTSQ_UB_USABLE) return;           // 188416
```

`TPipe`/`TBuf` 构造挪到守卫之后（与 eigh kernel 同形态，早退时不构造未分配的 buffer）。

**UB 占用**：512×256×4×3 仍是 28896 B / 15%，守卫不触发；
`m=4096,n=2048,k=8` 时 262368 B → 正确早退（这条专门验过，防止守卫写成摆设）。

**明确没做**：不动 `solution[3nk]` 写路径（b3 根因线，见 `../docs/lstsq-W21-后续执行-20261019.md`）、
不动 tile 大小、不动 DMA 策略。这些都是单变量议题，按规范 1 冻结到 12/12 Pass 之后。

**回滚**：直接用 `../best-submit-1of12/`。
