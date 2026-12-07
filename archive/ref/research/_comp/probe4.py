# -*- coding: utf-8 -*-
import json, urllib.request

def fetch(u):
    r = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=60).read().decode('utf-8'))

def listdir(repo, ref, path=''):
    u = 'https://gitcode.com/api/v5/repos/cann/%s/contents/%s?ref=%s' % (repo, path, ref)
    try:
        d = fetch(u)
        return [x['name'] + ('/' if x['type'] == 'dir' else '') for x in d]
    except Exception as e:
        return ['ERR: %s' % e]

for ref in ('master', 'task'):
    for path in ('', 'src', 'include', 'examples', 'docs'):
        print('ops-solver %-7s /%-9s -> %s' % (ref, path, listdir('ops-solver', ref, path)))
    print()

print('ops-math master / ->', listdir('ops-math', 'master', ''))
print('ops-math master /math ->', listdir('ops-math', 'master', 'math')[:80])
