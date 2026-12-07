#!/bin/bash
cd /home/wzh/go/cannjudge/eigh
export HOME=/home/wzh/go/pi-home
export OPENCODE_API_KEY="$OPENCODE_GO_API_KEY"
exec /home/wzh/go/bin/pi --provider opencode-go --model glm-5.3-flash -p --no-session \
"只做一件事：把 /home/wzh/go/cannjudge/eigh/ref/ 下已产出的结果整理成 ref/README.md（只写这一个文件，不要改动其它文件）。
内容必须来自真实产物，禁止编造：
1) 用法（jacobi_ref.py / gen_cases.py / run_check.py 各自的命令行与参数）
2) 把 ref/run_output_full.txt 的真实内容原样贴入（含 n512 那条 FAIL）
3) 结论：各用例 PASS/FAIL 统计；指出 n512_b01_L_random_garbage 的 orth=1.410e-04 超出 1e-4 判据（这是本轮最重要的发现，与 docs/验证-正交性漂移与缓解.md 一致）；给出内部 tol 与 sweep 数的观察
4) 末尾写 ## 交接说明（给主 Agent：算法要点/可用性/如何映射到 Ascend C）"
