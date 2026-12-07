#!/bin/bash
set -u
CFG=/home/wzh/.reasonix/config.toml
cp "$CFG" "$CFG.bak-20261018-2205" || exit 2
if tail -1 "$CFG" | grep -q '^~/.reasonix/config.toml'; then
  sed -i '$d' "$CFG"
  echo "removed trailing junk line"
else
  echo "last line not junk: $(tail -1 "$CFG")"
fi
wc -l "$CFG"
