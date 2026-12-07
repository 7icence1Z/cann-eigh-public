<think>Let me analyze this carefully. This is a serious technical question about optimizing a symmetric matrix eigenvalue decomposition (eigh) operator on Ascend 910B hardware for a competition. Let me think deeply about this.

**Background recap:**
- eigh operator: A = QΛQᵀ for A symmetric [*, n, n] float32, n∈[1,512], batch≤64
- 12 testcases, all must pass with strict tolerance
- Current UB-based Jacobi hits n≤156 due to UB=192KB limit
- GM scalar version failed (507035 error, likely perf-related RE)
- Have A. GM element-wise, B. row-streaming DataCopy, C. two-stage Householder+QL, D. blocked Jacobi+GEMM, F. small-n fast path / large-n slow path hybrid

**Key constraints:**
- NO calling libraries (SciPy/LAPACK/platform ops) — so we can't use dgesvj, dsyevr, etc. or ascend's built-in eigh
- Wait — the task says "不要建议调用现成库（SciPy/LAPACK/平台算子）或 CPU 回退——题面禁止". So calling platform's built-in eigh kernel is forbidden. We must implement from scratch using Ascend C primitives.
- Per-case no time limit but ~1200s soft wall
- One RE = cascade skip = 0 total

**Let me think about the directions:**

A (failed GM scalar) — confirmed bad.

B (DataCopy row-streaming): Keep A, Aᵀ, Qᵀ as three row-major copies in GM. Per rotation, DataCopy 6 rows into UB (2 from A, 2 from Aᵀ, 2 from Qᵀ), do scalar Jacobi rotation in UB, write back. The challenge is DataCopy count = O(n²)·sweeps. For n=512, sweeps ≈ 5-20 to converge, so 2.6M-10M DataCopy calls × row size n. Each row copy is 512*4 = 2KB, vectorized. Actually on Ascend, DataCopy with good stride/alignment can hit ~1-2 TB/s effectively. The actual bottleneck might be: (1) DataCopy overhead per call, (2) index computation per rotation, (3) scalar operations in UB.

C (Householder + QL/QR): O(n) memory in UB. Householder is a sequence of vector operations. The downside is convergence of QL/QR is sensitive and orthogonality can be lost; also implicit shift QR is complex to vectorize.

D (Blocked Jacobi + GEMM): Best performance ceiling but highest complexity. Ascend C has Matmul API (cube unit). Could partition QᵀAQ into blocks: diagonal block UB-Jacobi, off-diagonal via GEMM (rank-k update). This is the state-of-the-art for high-performance symmetric eigensolvers.

G (hybrid small-n / large-n): Pragmatic. The small-n fast path is solid (orth≈3e-7, recon≈1e-7). The large-n path needs to be chosen carefully.

**My recommendation:**

I would recommend **G + D** as the primary path, with **B as fallback** if D can't converge in time.

Reason: 
- D has the highest performance ceiling — for n=512, blocked Jacobi with cube GEMM updates is the standard high-end method (it's how LAPACK dsyevd works on modern CPUs)
- Ascend has a powerful cube unit — leaving it unused is leaving 90% of FLOPS on the table
- Block Jacobi naturally limits UB usage to √n×√n tiles
- G is naturally how we'd implement it: small-n (n≤156) uses current UB version; large-n uses blocked Jacobi

Actually wait, let me reconsider. The competition has a 12-testcase battery with various sizes. The tbest values suggest:
- S: 4 cases × ~0.45s
- M: 4 cases × ~1.75s
- L2: 2 cases × ~6s
- L1: 2 cases × ~9.3s

L1 with tbest ~9.3s suggests n close to 512 with batch=1, or some smaller n with high batch. Actually, tbest_i is the "best known time on platform", so the best competitor did it in 9.3s. To beat #1 with r<2.09, we'd need <9.3/2.09 ≈ 4.45s. For L2 (~6s tbest), we'd need <2.87s. These are aggressive targets.

For blocked Jacobi on Ascend 910B cube: theoretical TFLOPS for cube is on the order of hundreds of TFLOPS. For n=512, a blocked Jacobi might converge in 10-30 sweeps, each sweep with O(n³) work / block structure. So this is very feasible in seconds.

But — implementing blocked Jacobi with GEMM in Ascend C from scratch in a few weeks for a competition is risky. The "implementation complexity" is high.

**Alternative view: B is actually competitive for the time budget.**

Let me reconsider B. For n=512:
- One sweep: n(n-1)/2 rotations = 130816 rotations
- Per rotation: 6 DataCopy rows (2 rows of A, 2 of Aᵀ, 2 of Qᵀ) + scalar ops
- Wait, actually for round-robin Jacobi with UPLO=L, we have:
  - A[i,j] for j>i
  - Aᵀ[i,j] = A[j,i] (always equal for symmetric, but we maintain both for fast read)
  - Q same for Q and Qᵀ
- Each rotation: read 2 rows from A (i-th and j-th), 2 rows from Q (i-th and j-th), apply rotation, write back
- Per row read/write: n × 4B = 2KB for n=512
- DataCopy is the dominant cost if rows are vectorized

If DataCopy L1→UB hits full bandwidth (let's say 200 GB/s effective for n=512, 2KB rows), 130816 × 6 × 2KB = 1.5 GB per sweep. At 200 GB/s, 7.5 ms per sweep for data movement. Scalar ops in UB add overhead. 5-10 sweeps to converge → 50-100 ms theoretical lower bound. Then there's the Q accumulation cost.

Actually this looks very feasible. The question is whether DataCopy has per-call overhead that kills this. On Ascend, DataCopy is implemented via DMA and has a setup cost. If setup is 1μs per call × 130816 × 6 = 0.78s per sweep. That's bad.

Hmm. Need to think about this more carefully.

Actually, let me reconsider the actual approach.

**Alternative D-approach: tile-based Jacobi with on-the-fly rank-k update.**

Standard approach in MAGMA/etc.:
1. Partition QᵀAQ into nb×nb tiles (nb chosen so 3 nb² × 4B fits in UB; with 192KB, nb≤126)
2. For each (i,j) tile pair, do Jacobi sweep on the diagonal tile (UB-resident)
3. For each off-diagonal tile pair (i,j), apply the rotation via a rank-k update: this is a small GEMM
4. Q update is also small GEMMs

This way we use the cube unit, which is what Ascend 910B is designed for.

But implementing GEMM in Ascend C requires using the Matmul API which is essentially calling the hardware's built-in GEMM primitive — is that "calling a platform operator"? Hmm. The competition says "不要建议调用现成库". I'd interpret Matmul as a primitive operation (like memcpy), not as a library call. Ascend C's Matmul API is more like a builtin primitive than a library. So I'd say it's OK.

Actually, looking more carefully: the Ascend C Matmul API is the cube unit's GEMM. It's a low-level intrinsic, not a "library function". I think this is allowed.

If D is allowed (via Matmul), this is clearly the winning approach for large n.

**My recommendation:**

Primary: **G + D** — small-n fast path (existing UB Jacobi), large-n path is blocked Jacobi with cube GEMM updates (nb around 64-96).

Fallback: **B** — if D can't get implemented in time, B with optimized row-streaming can still pass.

But D is hard. Let me think about whether there's a simpler way.

**Simpler alternative: streaming Jacobi with explicit vectorization.**

What if we keep most of the current UB Jacobi structure but for n>156 we stream tiles? Specifically:
- For n>156, partition into column-blocks of size nb (nb≤156)
- Process block-column by block-column: DataCopy nb columns into UB, do Jacobi sweep on the block, then update the rest of A via ... hmm this is getting complicated.

Actually let me think about what's really simplest.

**Honest assessment:**

The cleanest path that I'm confident will work AND be fast enough is **B** with careful engineering:
- Maintain A, Aᵀ, Qᵀ as row-major in GM (already symmetric stored, but explicit copies help)
- One sweep = n(n-1)/2 rotations
- Each rotation: read rows i and j of A and Q (4 row-reads total, with reuse), apply Givens rotation scalar-style, write rows back
- Use Ascend C's DataCopy with stride/block stride for vectorized row transfers
- 5-15 sweeps typically converge

Risks of B:
1. DataCopy overhead per call might dominate. Mitigation: use 64-byte aligned transfers with vectorized reads.
2. Scalar operations in UB add latency. Mitigation: use SIMD-style VecBin/Simd intrinsics if available in Ascend C.
3. Convergence count may be high for some matrices. Mitigation: classical Jacobi with limit cycle detection; use threshold for off-diagonal elements.

I think **B is actually the safest bet for passing all 12 cases**, while **D is the best bet for winning**.

Given the risk profile and competition dynamic, I'd recommend:
- Primary path: **G (small-n) + B (large-n)** for guaranteed pass
- Secondary optimization: D for performance

But wait — the user asked "≤2 main recommendations + each one sentence reasoning". Let me commit to two:

**Recommendation 1: G + B hybrid.**
Reasoning: B's row-streaming DataCopy is the simplest path that scales to n=512 while reusing the existing per-rotation logic; combined with G's small-n UB fast path, it covers all n∈[1,512] with a single code path switch.

**Recommendation 2: G + D blocked Jacobi using cube Matmul API for the high-end performance ceiling.**
Reasoning: Ascend 910B's cube unit is the only path to beat #1's score; blocked Jacobi with nb×nb tiles and rank-k off-diagonal updates is the standard high-performance eigh pattern (MAGMA, PLASMA, etc.) and the only way to hit r<2.09 on L1.

Hmm but those are essentially the same hybrid. Let me pick one as primary and the other as backup.

Actually let me reconsider. The user says ≤2 main recommendations. Let me go with:

**Primary: B (row-streaming Jacobi).** Reasoning: it's the simplest implementation that scales to n=512, reusing the current per-rotation logic; the per-rotation DataCopy count is the risk but achievable.

**Secondary: D (blocked Jacobi with Matmul).** Reasoning: for the L1/L2 cases (large n, small batch), cube GEMM rank-k updates are the only way to beat tbest; can be developed incrementally after B passes all 12 cases.

Now let me think about the rest of the answer.

**First action step for B:**

Pseudocode-level:

```cpp
// Global memory layout:
// A_row[i,j,:]   — row i of A, padded to ALIGN bytes (row-major, n elements)
// At_row[i,j,:]  — row i of Aᵀ = column j of A (precomputed copy)
// Q_row[i,j,:]   — row i of Q (Qᵀ can be derived: Qᵀ[k,l] = Q_row[l,k])
// Wait, we need Qᵀ too. Maintain both? Or store Qᵀ column-major = Qᵀ[k,l] at GM[k,l*stride]?
// Simpler: store Qᵀ in column-major (i.e., Qᵀ[k,l] = q[l,k] — same as column-major Q)
// Actually: Qᵀ row-major is Q col-major. So store Q col-major (i.e., Qᵀ row-major).
// Equivalently: Q is stored as Qᵀ row-major, then "Q column k" = "Qᵀ row k" which is contiguous.

// Per rotation (i,j, c=cos, s=sin):
//   Load A row i (n elements), A row j (n elements)
//   For each k: a_new[i,k] = c*a[i,k] - s*a[j,k]
//                a_new[j,k] = s*a[i,k] + c*a[j,k]
//   Write back to GM
//   Same for Qᵀ row i and row j (or Q col i and Q col j if we store Qᵀ row-major)

// GM layout:
//   A     : [n, n] row-major, contiguous
//   Q     : [n, n] col-major (so Qᵀ is row-major) — same memory, just different indexing
//   At    : [n, n] row-major copy of Aᵀ (for fast column access of A)
//   Wait, if A is row-major and we need A[i,k] and A[j,k], we're reading 2 rows.
//   We don't need Aᵀ unless we want fast column access. For Jacobi rotation, we need to
//   update both A[i,j] position and the entire rows i and j. We don't need columns.
//   So: A row-major suffices. Qᵀ row-major (= Q col-major) is needed for Q rotation.

// So we have:
//   A: [n, n] row-major
//   Q: [n, n] col-major (this is Qᵀ stored row-major; we use it as Qᵀ directly)
//   workspace for partial products: not needed for B
```

OK let me think about the actual implementation. Each rotation reads rows i, j of A (2 × n elements), rows i, j of Qᵀ (2 × n elements), does scalar rotation, writes back. That's 4 DataCopy GM→UB and 4 DataCopy UB→GM per rotation.

Actually, we can reuse the row-i buffer across A and Qᵀ reads: load A row i → rotate → write back A row i. Then load A row j → rotate → write back. Then load Qᵀ row i → rotate → write back. Then load Qᵀ row j → rotate → write back. That's 8 DataCopy calls per rotation.

Or interleave: load both A and Qᵀ rows, rotate, write both. But then we need 4 UB buffers.

With UB = 192KB and rows of n=512, each row buffer is 2KB. 4 buffers = 8KB. Plus some scratch. Way under limit.

For n=512, 130816 rotations/sweep × 8 DataCopy = ~1M DataCopy per sweep. If we converge in 10 sweeps, 10M DataCopy. Each DataCopy is 2KB → 20GB moved. At 200 GB/s, 0.1s theoretical. Plus scalar rotation: per rotation, ~5 scalar ops × n elements = 2560 scalar ops for n=512. At 1 op/cycle × 32-wide SIMT × 1GHz → ~80 GOps/s for scalar. 10M rotations × 2560 ops = 25.6 GOps. At 80 GOps/s, 0.32s. Total <0.5s per large case. That's way faster than 4.45s.

Hmm, but scalar throughput on Ascend is much lower than 80 GOps/s for "scalar" code. The Vector Unit can do 128 fp32 ops/cycle/AICore at ~1GHz = 128 GFLOPS. Scalar Add/Mul are on the same vector unit when vectorized. So if we use vector ops on n=512 elements at a time, we get 128 GFLOPS, so 25.6G ops / 128G ops/s = 0.2s. Total theoretical for n=512 with 10 sweeps: ~0.3-0.5s. Easily beats tbest.

Actually wait, for n=512 with batch=1 (or small batch), this seems quite fast. The question is whether the per-DataCopy overhead (init/setup) is negligible.

Looking at Ascend C docs (from memory): DataCopy between GM and UB has overhead on the order of a few microseconds for setup + DMA latency. For 2KB chunks, DMA might be fully overlapped, but the setup cost matters.

Let's estimate: assume 5μs per DataCopy (optimistic, might be more). 10M × 5μs = 50s. That's bad.

If 1μs per DataCopy (pessimistic for hardware), 10s. Still bad for the 4-9s cases.

If 0.1μs per DataCopy (sub-microsecond, hardware-fast), 1s. OK.

Hmm, the truth is somewhere in between. This is a real concern.

**Better approach: batch multiple rotations per kernel.**

Actually, in Jacobi we typically process a sweep as a whole — sweep = n(n-1)/2 rotations. We could batch a whole sweep into a single kernel and amortize DataCopy overhead.

But Ascend C doesn't directly support "loop with persistence" — well, it does (the kernel function runs to completion). So one kernel = one full eigh call.

Within the kernel, we can pipeline DataCopy with compute using double-buffering. Use two UB buffers, alternate which is being computed on vs being filled.

But the rotation algorithm is sequential (each rotation modifies A and Q, so the next rotation sees the modified matrix). So we can't parallelize rotations within a sweep. But we CAN pipeline the loads.

Let me think... Actually, for a single rotation, we need rows i and j. If we pre-issue DataCopy for rows i and j, then do compute on a different buffer, we can pipeline. But the next rotation needs rows i' and j' which</think>


