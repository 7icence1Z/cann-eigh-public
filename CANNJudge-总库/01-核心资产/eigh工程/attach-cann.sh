#!/usr/bin/env bash
# 把 cann-go tmux 会话拉到前台（供 Windows 终端窗口 attach）
export PATH="/home/wzh/go/bin:$PATH"
exec tmux attach -t cann-go
