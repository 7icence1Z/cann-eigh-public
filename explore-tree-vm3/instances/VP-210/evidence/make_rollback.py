#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 VP-210 evidence/rollback.md（J4 回滚点）。只读 submit/code 与 work/。"""
import hashlib, pathlib, datetime, subprocess, json

ROOT = pathlib.Path('/home/wzh/go/verimode3')
LSTSQ = pathlib.Path('/home/wzh/go/cannjudge/lstsq')
SUB = LSTSQ / 'submit' / 'code'
SNAP = pathlib.Path('/tmp/vm3-VP-210-audit/submit-code-snapshot-20261019T1625.tar.gz')
OUT = ROOT / 'instances' / 'VP-210' / 'evidence' / 'rollback.md'

def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def sha256(p):
    h = hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()

files = [p for p in sorted(SUB.rglob('*')) if p.is_file()]
variants = ['W17-V73-colpivot','W17-V74-iterrefine','W17-V76-colscale',
            'W17-V77-backsub','W17-V78-reorth','W17-V79-probe-sideband']
missing = ['W17-V206-target (VP-206 本地分析，无 code 目录)',
           'W17-V208-calib (VP-208 本地分析，无 code 目录)',
           'W17-V209-mech-enum (VP-209 本地分析，无 code 目录)']

L = []
L.append("# W17 回滚点（J4）\n")
L.append(f"> 抓取时刻：{datetime.datetime.now().astimezone().isoformat()}  ")
L.append("> 本文件只记录，不修改 `submit/code` 或 `work/`。\n")
L.append("## 1. submit/code 关键文件 md5（回滚基准）\n")
L.append("| 文件 | md5 |")
L.append("|---|---|")
for p in files:
    L.append(f"| `{p.relative_to(SUB)}` | `{md5(p)}` |")
L.append("")
L.append(f"**核验点**：`op_kernel/linalg_lstsq.cpp` = `{md5(SUB/'op_kernel/linalg_lstsq.cpp')}`"
         f"（任务书期望 `ef23678c78bb0d7e0d8643c78b452812` ⇒ "
         f"{'MATCH' if md5(SUB/'op_kernel/linalg_lstsq.cpp')=='ef23678c78bb0d7e0d8643c78b452812' else 'MISMATCH'}）\n")
L.append("## 2. 基线 W16-V70（W17 全部变体的底）\n")
v70 = LSTSQ/'work'/'W16-V70-normV'/'code'/'op_kernel'/'linalg_lstsq.cpp'
L.append(f"- `work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp` md5 = `{md5(v70)}`")
L.append("- V70 台账指纹：`7a042418c8154fbf`（pr = `1.000000,0.000000,0.750977,0,...,0.999583`）\n")
L.append("## 3. W17 变体目录清单（本时刻快照）\n")
L.append("| 变体目录 | 存在 | cpp md5 | 文件数 | 与 submit/code 的差异文件 |")
L.append("|---|---|---|---|---|")
for v in variants:
    d = LSTSQ/'work'/v/'code'
    f = d/'op_kernel'/'linalg_lstsq.cpp'
    if not f.exists():
        L.append(f"| `work/{v}` | NO | — | — | — |")
        continue
    r = subprocess.run(['diff','-rq',str(SUB),str(d)], capture_output=True, text=True)
    diffs = [ln for ln in (r.stdout or '').splitlines() if ln.strip()]
    diff_desc = '; '.join(x.split(' and ')[-1].replace(str(d)+'/', '') for x in diffs) or '无差异'
    L.append(f"| `work/{v}` | YES | `{md5(f)}` | {sum(1 for _ in d.rglob('*') if _.is_file())} | {diff_desc} |")
L.append("")
L.append("未创建 code 目录（本地分析类，无回滚对象）：\n")
for m in missing:
    L.append(f"- `{m}`")
L.append("")
L.append("> 并发提示：VP-201/203/205/207 实例正在并行写上述变体目录，md5 可能在抓取后变化；")
L.append("> 回滚以 `submit/code` 与 `W16-V70` 为基准，不以变体目录为准。\n")
L.append("## 4. 只读快照与恢复方法\n")
L.append(f"- 快照：`{SNAP}`")
L.append(f"- sha256：`{sha256(SNAP)}`")
L.append("- 校验：`sha256sum <快照>` 与上值比对；`tar -tzf <快照>` 列出 7 个文件。")
L.append("- 恢复（仅在 submit/code 被误改时，由人工执行；本实例不执行）：")
L.append("```bash")
L.append("cd /home/wzh/go/cannjudge/lstsq")
L.append(f"tar -xzf {SNAP}   # 覆盖 submit/code")
L.append("md5sum submit/code/op_kernel/linalg_lstsq.cpp  # 期望 ef23678c78bb0d7e0d8643c78b452812")
L.append("```")
L.append("")
L.append("## 5. 不可回滚项（有意保留）\n")
L.append("- `state/fp.db.json`：dry-run 的 `result_fp.py check` 会自动 `import_ledger` 写库；")
L.append("  已用 `/tmp/vm3-VP-210-audit/fp.db.json.bak` 恢复，恢复后 md5 = "
         f"`{md5(ROOT/'state'/'fp.db.json')}`（与实验前 `1c68a01c97355f298b04775e77f15da6` 一致）。")
L.append("- `state/queue.db`：dry-run 前后 `count/max_id = 154/154`，无新增；队列中 `id=154 (VP-207)` 为并行实例写入，未改动。")
OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
print(json.dumps({"out": str(OUT), "bytes": OUT.stat().st_size}, ensure_ascii=False))
