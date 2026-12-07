#!/bin/bash
cd /home/wzh/go/cannjudge/eigh
export HOME=/home/wzh/go/pi-home
export OPENCODE_API_KEY="$OPENCODE_GO_API_KEY"
exec /home/wzh/go/bin/pi --provider opencode-go --model glm-5.3-flash -p --no-session \
  "读取 /home/wzh/go/cannjudge/eigh/tasks-pi.md 并严格执行其全部要求。全程自主完成，不提问，必须实际运行自检脚本并把真实输出写入 ref/README.md。"
