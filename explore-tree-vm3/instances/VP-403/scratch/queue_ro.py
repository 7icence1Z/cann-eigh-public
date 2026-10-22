#!/usr/bin/env python3
# 只读查询 queue.db，列出最近提交记录（不修改任何状态）
import json
import sqlite3
import sys

db = sys.argv[1] if len(sys.argv) > 1 else '/home/wzh/go/verimode3/state/queue.db'
c = sqlite3.connect('file:' + db + '?mode=ro', uri=True)
c.row_factory = sqlite3.Row
cols = [r[1] for r in c.execute('PRAGMA table_info(submissions)')]
print('COLUMNS:', cols)
rows = list(c.execute('SELECT * FROM submissions ORDER BY id DESC LIMIT 25'))
for r in rows:
    d = dict(r)
    keep = {k: d.get(k) for k in ('id', 'vp', 'instance', 'status', 'attempts', 'sid', 'sink', 'created_at', 'updated_at', 'error')}
    print(json.dumps(keep, ensure_ascii=False))
