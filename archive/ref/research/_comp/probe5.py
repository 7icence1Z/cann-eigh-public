# -*- coding: utf-8 -*-
import json, urllib.request

def fetch(u):
    r = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=60).read().decode('utf-8'))

def listdir(path, ref='master'):
    u = 'https://gitcode.com/api/v5/repos/cann/ops-solver/contents/%s?ref=%s' % (path, ref)
    try:
        d = fetch(u)
        out = []
        for x in d:
            out.append('%s%s(%s)' % (x['name'], '/' if x['type'] == 'dir' else '', x.get('size') or 0))
        return out
    except Exception as e:
        return ['ERR %s' % e]

for p in ('src/cheevj', 'src/cheevj/kernel', 'src/cheevj/arch35', 'src/utils', 'docs/zh'):
    print('%-22s -> %s' % (p, listdir(p)))
    print()

print('--- docs/api_list.md (first 3000 chars) ---')
try:
    u = 'https://raw.gitcode.com/cann/ops-solver/raw/master/docs/api_list.md'
    r = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    txt = urllib.request.urlopen(r, timeout=60).read().decode('utf-8', 'replace')
    print(txt[:3000])
except Exception as e:
    print('ERR', e)
