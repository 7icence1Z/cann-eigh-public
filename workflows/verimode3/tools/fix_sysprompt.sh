#!/bin/bash
set -u
mkdir -p /home/wzh/.reasonix/prompts
if [ -f /home/wzh/.reasonix-local/prompts/system.md ]; then
  cp /home/wzh/.reasonix-local/prompts/system.md /home/wzh/.reasonix/prompts/system.md
  echo "copied: $(wc -c < /home/wzh/.reasonix/prompts/system.md) bytes"
else
  echo "source missing"
fi
ls -la /home/wzh/.reasonix/prompts/
