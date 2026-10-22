# W24-VP606-eps — eigh n=50 的 2% 反号：deflation/EPS 阈值对齐 LAPACK

结论：**FAIL**（假设否证）。详见 `docs/W24-VP606-eps.md` 与
`/home/wzh/go/verimode3/instances/VP-606/{result.json,notes.md,evidence/}`。

基准 kernel = `submit/code/op_kernel/linalg_eigh.cpp`（md5 936c99bc…，仿真默认编译件）。
变体（不提交，仅暂存）在 `/tmp/vm3-VP-606-eps/`：varA=2^-52/2^-104、varB=2^-48/2^-96、varC=1e-6（诊断）。
三个变体在本地的 n=50 b=3 反号率全部为 0.000%（与基准相同）⇒ 反号率下降 0% < 50% ⇒ FAIL。
