#!/usr/bin/env python3
"""gen-payload.py — 从 bot/src 生成 _payload.json（3 个可编辑文件）

平台端只有 3 个文件可编辑（其余 4 个为只读，不提交）：
  op_host/linalg_eigh.cpp
  op_kernel/linalg_eigh.cpp
  op_kernel/linalg_eigh_tiling.h

用法:
  python3 gen-payload.py                # 生成到默认位置（bot/_payload.json）
  python3 gen-payload.py --check        # 只校验不写
  python3 gen-payload.py --src DIR --out FILE
"""
import argparse
import json
import os
import sys

DEFAULT_SRC = '/mnt/c/Users/汪子恒/cannjudge-bot/src'
DEFAULT_OUT = '/mnt/c/Users/汪子恒/cannjudge-bot/_payload.json'
FILES = [
    'op_host/linalg_eigh.cpp',
    'op_kernel/linalg_eigh.cpp',
    'op_kernel/linalg_eigh_tiling.h',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=DEFAULT_SRC, help='提交源目录（含 op_host/ op_kernel/）')
    ap.add_argument('--out', default=DEFAULT_OUT, help='输出 _payload.json 路径')
    ap.add_argument('--check', action='store_true', help='只校验，不写文件')
    args = ap.parse_args()

    payload = {}
    ok = True
    for f in FILES:
        p = os.path.join(args.src, f)
        if not os.path.exists(p):
            print(f'[MISS] {f}  不存在: {p}')
            ok = False
            continue
        content = open(p, encoding='utf-8').read()
        if len(content.strip()) < 50:
            print(f'[EMPTY] {f}  内容过短（{len(content)}B）')
            ok = False
            continue
        payload[f] = content
        print(f'[OK] {f}  {len(content)}B')

    if not ok:
        print('校验失败——不生成 payload')
        return 1

    if args.check:
        print('check 通过（未写文件）')
        return 0

    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False)
    print(f'payload 已生成: {args.out}（{len(payload)} 文件）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
