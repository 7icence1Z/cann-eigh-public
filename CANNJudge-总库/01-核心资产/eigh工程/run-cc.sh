#!/bin/bash
export PATH=/home/wzh/go/bin:$PATH
export CLAUDE_CONFIG_DIR=/home/wzh/go/cc-zen
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
cd /home/wzh/go/cannjudge/eigh
exec claude --dangerously-skip-permissions --model claude-sonnet-5-5 -p \
  "你是 Ascend C 算子工程师。按照 /home/wzh/go/cannjudge/eigh/tasks-cc.md 的说明，在 /home/wzh/go/cannjudge/eigh/src/ 中实现完整的工程骨架（含 CMakeLists、op_host、op_kernel、op_api、tests、examples、README），并尝试一次 cmake 构建，把命令与输出写进 src/README.md 的构建验证一节。最后在 src/README.md 末尾写 ## 交接说明。"
