import json

P = '/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl'
C0 = '6aba2ce4694b590c3ccb5bb4'
OUT = '/home/wzh/go/verimode3/instances/VP-409/evidence/ledger_c0.json'

rows = []
for i, l in enumerate(open(P, encoding='utf-8'), 1):
    l = l.strip()
    if not l:
        continue
    try:
        d = json.loads(l)
    except Exception:
        continue
    c0 = None
    for c in d.get('cases') or []:
        if c.get('id') == C0:
            c0 = c
    c0 = c0 or {}
    rows.append({
        'ln': i,
        'ts': (d.get('ts') or '')[:19],
        'variant': d.get('variant', ''),
        'status': d.get('status', ''),
        'md5': (d.get('source_md5') or '')[:12],
        'c0_time': c0.get('time'),
        'c0_status': c0.get('status'),
        'c0_pr': c0.get('pr'),
    })

print(f"{'ln':>4} {'ts':19} {'variant':28} {'status':14} {'md5':12} {'c0_time':>12} {'c0_st':10} pr")
for r in rows:
    print(f"{r['ln']:>4} {r['ts']:19} {r['variant'][:28]:28} {r['status'][:14]:14} "
          f"{r['md5']:12} {str(r['c0_time']):>12} {str(r['c0_status'])[:10]:10} {r['c0_pr']}")

json.dump(rows, open(OUT, 'w'), ensure_ascii=False, indent=1)
print('wrote', OUT)
