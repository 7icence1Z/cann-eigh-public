# L-04 · tSol 容量与写入索引（假设：alloc < n*k*4 导致 507035）

**怎么测**：①静态定位 `grep -n "tSol\|ubSol" submit/code/op_kernel/linalg_lstsq.cpp` → `:64 InitBuffer(tSol,(mN*mK+7u)/8u*32u+32u)`、`:271 ubSol.SetValue(i*mK+c)`、`:278-279 DataCopyPad(..., mN*mK*sizeof(float))`；②数值仿真 `python3 /tmp/vm3-L-04/work/sim_tsol.py tsol_sim.json`（平台 5 档 + 非 8 倍数边界 + 穷举 n,k∈[1,2048]）；③布局仿真 `g++ -O2 sim_ub_layout.cpp -o sim_ub_layout && ./sim_ub_layout`（真实 UB 布局 + canary + 漏乘 32 的阳性对照）；④端到端 tikicpulib CPU 仿真 5 档。

**结论**：alloc = ceil(n*k/8)*32+32 ≥ 4*n*k+32 > need，恒多 32~60 字节；5/5 档 short?=false，穷举 4194304 组 violations=0；反事实公式（漏乘 32）5/5 报警，证明检测器有效 → 假设被证伪（FAIL = 假设不成立，非证据缺失）。
**端到端**：tikicpulib 5 档全 PASS（G1 341.5ms rel=3.3e-06 / G2b 2755.1ms / G2a 6832.1ms / G3b 45297.3ms / G3a 112548.9ms rel=1.3e-03，bad_sol=bad_res=0）；tSol 若真不足会先触发 `kernel_tensor_impl.h:351` 的 `dataLen > index*sizeof(T)` 断言 abort，实测无。
**坑**：JSON 必须写文件而非 stdout（否则与表格混一起不可解析）；`InitBuffer(len)` 的 len 是**字节**且 `TBuf::Get<float>()` 的 dataLen=bufLen（字节），别按元素数理解；cpu_sim 的 npuchk 会涨到 GB 级，必须 `NPUCHK_MAX_MB` 封顶并用 `LSTSQ_CPU_SIM_OUT` 按实例隔离；G3a 单档 CPU 仿真约 112s，预算要留够。
**复现**：
```
S=/tmp/vm3-L-04/lstsq; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/
python3 /tmp/vm3-L-04/work/sim_tsol.py tsol_sim.json
g++ -O2 -std=c++17 /tmp/vm3-L-04/work/sim_ub_layout.cpp -o sim_ub_layout && ./sim_ub_layout
bash $S/local/cpu_sim/build_and_run_lstsq.sh --m=768 --n=384 --k=4
```
