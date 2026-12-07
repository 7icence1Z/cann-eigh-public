#!/bin/bash
cd /home/wzh/go/cannjudge/eigh
exec bash /home/wzh/go/reasonix-scripts/codex-ds.sh exec --skip-git-repo-check --sandbox workspace-write \
  "读取 /home/wzh/go/cannjudge/eigh/tasks-codex.md 并严格执行其全部要求。全程自主完成，不提问，最终必须把报告写入 docs/技术选型-v1.md。"
