#!/usr/bin/env python3
"""只读：列出 queue.db 里某 vp 的全部条目（供 VP-406 观察队列状态）。"""
import sqlite3
import sys

db = sys.argv[1] if len(sys.argv) > 1 else "/home/wzh/go/verimode3/state/queue.db"
vp = sys.argv[2] if len(sys.argv) > 2 else "VP-406"
c = sqlite3.connect(db)
for r in c.execute("SELECT id,vp,instance,status,payload,created_at,sid,error "
                   "FROM submissions WHERE vp=? ORDER BY id", (vp,)):
    print(r)
