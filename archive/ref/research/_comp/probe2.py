import json, urllib.request
def fetch(u):
    r=urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0','Accept':'application/json'})
    return json.loads(urllib.request.urlopen(r,timeout=60).read().decode('utf-8'))

print("===== our team across ALL rows (any status), clone v2 =====")
for page in range(1,4):
    j=fetch('https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19/ranking?page=%d&size=25'%page)
    for r in (j.get('rows') or []):
        n=r['team']['team_name']
        if 'Illll' in n or 'U-I' in n or 'illll' in n.lower():
            print('  rank=%s team=%s score=%s status=%s time=%s sub=%s'%(r['rank'],n,r.get('score'),r.get('status'),r.get('create_time'),r.get('submission_id')))

print()
print("===== ops-solver master tree: paths matching eig/syev/heev/svd/linalg =====")
t=fetch('https://gitcode.com/api/v5/repos/cann/ops-solver/git/trees/master?recursive=1')
paths=[e['path'] for e in t['tree']]
print('  total entries:',len(paths),' truncated:',t.get('truncated'))
import re
hit=[p for p in paths if re.search(r'(?i)(eig|syev|heev|svd|spectral|selfadj)',p)]
print('  keyword hits:',hit if hit else 'NONE')
tops=sorted(set(p.split('/')[0] for p in paths))
print('  top-level:',tops)
srcs=sorted(set('/'.join(p.split('/')[:2]) for p in paths if p.startswith('src/')))
print('  src/*:',srcs)
