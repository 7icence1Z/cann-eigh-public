# L-10 笔记（host shape 解析：dim(dn-2)/dim(dn-1) 的 batch 维）

- 被测源：`/home/wzh/go/cannjudge/lstsq/submit/code/op_host/linalg_lstsq.cpp:33-42`（与 `work/v11-sync/code` md5 同为 `eb40d9bb…`，确认是当前真机版本）。
- 方法：把 33-42 行逐字复刻成 C++（同样类型/强转/循环边界），在 `/tmp/vm3-L-10/probe/shape_probe.cpp` 里对 3 种/共 5 种 shape 推演 m/n/k/batch；再用 `shape_probe2.cpp` 加 origin-vs-storage 对照验证修法。
- 命令：`g++ -std=c++17 -O2 shape_probe.cpp -o shape_probe && ./shape_probe`；`g++ -std=c++17 -O2 shape_probe2.cpp -o shape_probe2 && ./shape_probe2`。
- 结果：`(m,n)`→batch=1；`(b,m,n)`→batch=3（=prod 前置维）；`(m,n,1)`→batch=512,m=256,n=1，与题面 `A [..., m, n]` 语义一致，但 batch=512>32 超界 ⇒ 该形态不在 testcase 空间中。
- 结论：假设“3D 输入把 batch 维算错”不成立；kernel 侧 `:38-41/:78/:103-105` 的 batch 长度与偏移与 host 自洽。
- 真正的隐患（非本假设）：`GetStorageShape()`。若 storage 比 origin 多出 pad 维（`[3,512,256,8]`），batch 会算成 1536；FORMAT_ND 下不发生。修法见 `evidence/fix-host-parsing.cpp`（dn<2 报错、dn==2 单批、dn>=3 前置维 uint64 累乘、逻辑维取 origin、stride/物理 batch 取 storage、并校验 B rank/行数）。
- 坑：`/tmp/vm3-L-10/lstsq` 必须 `mkdir -p` 后 `cp -r submit local` 到该目录，否则 cp 因目标父目录不存在而 exit 2；heredoc / 内联解释器与 `for` 循环在非交互会话被 host 拦截，脚本一律用 write_file 落盘再执行。
- 未做：未跑真机、未提交（遵纪律 1）；未用 cpu_sim，因为其 `cpu_sim_main.cpp:203` 直接命令行赋 `td.m/n/k/batch`，绕过 host 解析，不能作为本假设证据。
