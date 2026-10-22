# L-11 workspace 公式对账（host 分配 vs kernel mOffEnd）

**结论先行**：假设否证 —— host `(2*n*mp+2*k*mp)*batch*4+1024` 与 kernel `mOffEnd` 元素数严格相等，
字节差恒 **+1024 B（host 多给）**；题面域 2429 万组穷举 + CPU 仿真 canary 实测均 0 越界。

- 怎么测：按任务书复制 `{submit,local}` 到 `/tmp/vm3-L-11/lstsq`，grep 定位 host:52-54 / kernel:35,43-48；
  代数展开（kernel `mOffEnd=2(n+k)·mp·b`，host `=4·mOffEnd+1024`）；`ws_reconcile.cpp` 枚举 10800 组；
  `ws_domain.cpp` 穷举题面域 m≤1024,n≤min(m,512),k≤64,b≤32（2429 万组）；canary harness 运行时复核。
- 关键数值：m=512,n=256,k=8,b=1 → host 1,082,368 B / kernel 1,081,344 B / Δ=1024 B；
  m=512,n=256,k=4 canary：touched=266240=mOffEnd，超 mOffEnd 0 B，金丝雀污染 0 words。
- 坑：①`work/v11-sync` kernel md5 与 submit 不同，diff 仅 PRINTF 探针 + 4×PipeBarrier，不动偏移；
  ②kernel `alignUp8` 是 uint32，m≥0xFFFFFFF9 回绕（题面 m≤1024 不可达，且方向不越界）；
  ③反事实：host 若漏乘 mp，m=513,n=256,k=8,b=1 会少给 14,784 B（但 host:53 已乘 mp）。
- 复现：
  `S=/tmp/vm3-L-11/lstsq; mkdir -p $S; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/; sed -n '44,56p' $S/submit/code/op_host/linalg_lstsq.cpp`
  `g++ -std=c++17 -O2 /tmp/vm3-L-11/probe/ws_domain.cpp -o /tmp/vm3-L-11/probe/ws_domain && /tmp/vm3-L-11/probe/ws_domain`
  `bash /tmp/vm3-L-11/build-probe.sh --m=512 --n=256 --k=4 --batch=1`
