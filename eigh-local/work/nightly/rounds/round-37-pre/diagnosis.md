# Round 37 baseline diagnosis

## Scope / source inspection
- Inspected `submit/code/op_kernel/linalg_eigh.cpp` and `submit/code/op_host/linalg_eigh.cpp` before any edits; byte-for-byte pre-edit snapshots are `linalg_eigh_kernel.cpp` and `linalg_eigh_host.cpp` in this directory.
- The planned `Dlamrg` helper is already present at kernel lines 72–117 and is already called at the two planned sites: `M1DDlaed2` line 1836 and `M1DDlaed1` line 2077. It traverses the right run according to `dtrd2`, compares the two-float values lexicographically, and selects the left run on exact equality (`firstLe` at lines 91–92). Rewiring or changing the prescribed stable merge would duplicate already-live behavior rather than address the measured failure.
- The >128 path is still disabled: kernel `iFloats` uses the 128 limit at line 2623, `Process()` sends `n>128` to the placeholder/Jacobi `else` at line 2758 onward, and host workspace is currently allocated only for `50<n<=256` with `6*n^2+12*n+128` TwoFloat slots/core. But activating it would be unsafe: `tA` and `tQ` are unconditionally allocated as `n*n` UB floats each at lines 2617–2618, and the UB guard at lines 2586–2588 returns above available capacity. No >128 expansion was attempted.

## Reproducible benchmark evidence
Command: `OUT=/tmp/round37_diag bash work/dstedc/sim/run.sh 100 1 0 12345 /tmp/round37_diag/sim_out.txt`, followed by `PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py ...` (run and analysis performed in one shell because the harness cleans temporary paths between calls).

Observed checker result: `pr_V=0.990100`, `mism=99/10000`, `反号列=1/100`, `pr_w=1.000000`, `λ_relmax=2.816e-07`.

Independent NumPy column diagnosis: the only mismatching column is zero-based 99; dot(`V[:,99]`, golden `Q[:,99]`) = `-1.0000000030835134`; `||V[:,99]||²=1.0000000061670291`; `max|V[:,99]+Q[:,99]|=1.2542349048239032e-08`, while `max|V[:,99]-Q[:,99]|=0.5521626934576509`. Its eigenvalue is `5.6864513583258436`; the gap to the preceding eigenvalue is `0.56492594115391626` (not a near-degenerate tie). The smallest adjacent gap in the entire spectrum is `0.027108558536750316` at zero-based pair 19.

## Conclusion
The requested stable-merge work is already connected and satisfies left-run priority on exact equality. The sole baseline defect is an otherwise accurate, normalized, isolated sign reversal of the top eigenvector with a wide eigengap; therefore the proposed tie-break does not explain this measured failure. A change to the merge would lack causal evidence and could perturb LAPACK ordering. No kernel/host edit was made; this artifact preserves a reusable, numerically specific counterexample and the reason for declining an unsafe/no-op edit.
