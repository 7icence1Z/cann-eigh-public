# w395-batch-blocks — explicit one-matrix-per-block batch loop, dead cross-core scaffolding deleted

Base: `w386-qv-2col` (= current `best-submit-12of12`, platform 12/12, all 0.00 %).
Only the batch loop and the (never-taken) parallel scaffolding changed.

## 1. The loop change

Before (w386):

```cpp
const bool parOk = false;
const int64_t nSub        = parOk ? (blkNum / batch) : 1;
const int64_t sub         = parOk ? (blkIdx / batch) : 0;
const int64_t batchStart  = parOk ? (blkIdx % batch) : blkIdx;
const int64_t batchStride = parOk ? batch : blkNum;
...
for (int64_t b = batchStart; b < batch; b += batchStride) { ... }
```

After (w395):

```cpp
const int64_t nSub = 1;
const int64_t sub  = 0;
...
for (int64_t m = blkIdx; m < batch; m += blkNum) { ... }
```

Block `blkIdx` owns matrices `m = blkIdx, blkIdx + blkNum, ... < batch`; with the
host's `SetBlockDim(40)` and `batch <= 4` on the statement cases, blocks
`0..batch-1` each run exactly one matrix and blocks `>= batch` execute the loop
zero times (`for` condition false immediately) — no GM write, no barrier, no spin.

Deleted in the same edit (all provably dead, since `nSub == 1` was already
hard-wired by `parOk = false`):

* `__aicore__ inline void EighParSync() {  }` and all 10 `if (nSub > 1) EighParSync();`
  call sites (M1DTriagPar ×5, M1DSolve2Gm ×4 — one of them inside the trailing
  `if (parOk) { ... }` block, which is gone too);
* `parOk`, `batchStart`, `batchStride`, and the `sub`/`nSub` arguments of the
  `M1DSolve2Gm(...)` call (the defaults `sub = 0, nSub = 1` are used);
* `if (sub == 0)` around the W/V write-back (always true) and `|| nSub != 1` in
  `if (n != 256 || nSub != 1)` (a constant `false`, so the condition is `n != 256`).

`grep -c 'EighParSync\|parOk\|batchStart\|batchStride'` = 0 in this variant. There
is no inter-block communication of any kind left in the file.

## 2. Per-matrix resources — verified disjoint

| resource | how it is per-matrix | shared? |
|---|---|---|
| GM workspace slice | `wsB = workspace_ + EIGH_WS_PAD_BYTES + (m % blkNum)*EighGmSliceFloats(n)`; host allocates `min(batch, cores)` slices, so slice `m` is matrix `m`'s alone (`m % blkNum == m` for every statement case; when `batch > blkNum` a block re-uses one slice for its own successive matrices, never concurrently) | no |
| `gmQ`, `redGm` | offsets inside that same slice | no |
| UB tiles (`tA,tQ,tw,tM1,tI,tQb,tSz,tSv`) | `TPipe/TBuf` are per-block private by construction (hostsim: per-thread) | no |
| output `W`, `V` | `gW = w + m*n`, `gV = V + m*n*n` — matrix `m`'s own region | no |
| input `A` | read-only, `srcA = Agm + m*n*n` | read-only |
| eigenvalue scratch | UB `W` tile only; no GM scratch is shared | no |

Nothing had to be re-indexed: every per-matrix offset was already a function of
the matrix index, which is now `m` instead of `b`. The only pre-existing
`(b % blkNum)` slice index became `(m % blkNum)` with identical semantics.

## 3. Evidence

* 17-config set (8 mandatory + n=64 u0/u1, b=2 u1, b=4, seeds 7/999/12345, n=128,
  n=50 b=3, n=200 b=3 u1), each run at `blocks=1` **and** `blocks=batch`:
  `max|dV| = max|dW| = 0` vs `w386` (and vs `w372`) on all of them, and the base
  `w386` itself is bit-identical at `blocks=1` vs `blocks=batch` (work/w395/bitcmp17.log).
* `work/w383/harness.py --bitcmp` 27 configs vs w386 at `blocks=1` and at
  `blocks=40`: WORST `max|dV| = max|dW| = 0` (bitcmp27_blocks1.log, bitcmp27_blocks40.log).
* stripped package rebuilt from `work/w395/pkg`: 17/17 EXACT again (bitcmp17_pkg.log).
* `presubmit.py w395-batch-blocks --expect=12 --expect-plat=8`: devcheck PASS,
  suite PASS 12/12, platform proxy 8/12, guard PASS.

## 4. Platform expectation (read this before interpreting the run)

w386 **already** used `batchStart = blkIdx, batchStride = blkNum` (`parOk = false`),
i.e. one matrix per block. w395 is therefore a *behaviour-preserving* cleanup, not
a new mapping: its platform times must come out ≈ `w386`'s (tc3 522, tc9 595,
tc6 358, tc12 344 ms). Those numbers are **per-matrix** device times, not
`batch × per-matrix`: see `work/w395/REPORT.md` §3 for the arithmetic that shows
blocks already run concurrently.
