# -*- coding: utf-8 -*-
import json, urllib.request, re

def fetch(u):
    r = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=60).read().decode('utf-8'))

print('===== ORIG v1: all our rows =====')
for page in range(1, 6):
    j = fetch('https://cannjudge.cn/api/problems/6ab0ff0ab0477ec41e34ea53/ranking?page=%d&size=25' % page)
    for r in (j.get('rows') or []):
        n = r['team']['team_name']
        if 'Illll' in n or 'U-I' in n:
            print('  ORIG rank=%s score=%s status=%s time=%s' % (r['rank'], r.get('score'), r.get('status'), r.get('create_time')))

for repo in ('ops-solver', 'ops-math'):
    print()
    print('===== %s branches =====' % repo)
    try:
        b = fetch('https://gitcode.com/api/v5/repos/cann/%s/branches' % repo)
        print('  ', [x.get('name') for x in b][:20])
    except Exception as e:
        print('  ERR', e)

print()
print('===== ops-math: paths matching svd/eigh/syev =====')
t = fetch('https://gitcode.com/api/v5/repos/cann/ops-math/git/trees/master?recursive=1')
paths = [e['path'] for e in t['tree']]
print('  total entries:', len(paths))
hit = [p for p in paths if re.search(r'(?i)(/svd|eigh|syev|heev|self_adjoint)', p)]
print('  hits:', hit[:40] if hit else 'NONE')
