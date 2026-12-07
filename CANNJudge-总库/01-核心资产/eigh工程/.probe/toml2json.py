import tomllib, json, os

SRC = '/home/wzh/.reasonix-local/config.toml'
OUT = '/home/wzh/go/cannjudge/eigh/.probe/plugins.json'

with open(SRC, 'rb') as f:
    d = tomllib.load(f)

plugins = d.get('plugins', []) or []
out = {}
for p in plugins:
    name = p.get('name') or p.get('id') or p.get('server')
    if not name:
        continue
    entry = {}
    for k in ('command', 'args', 'env', 'url', 'type', 'transport'):
        if k in p:
            entry[k] = p[k]
    out[name] = entry

with open(OUT, 'w') as f:
    json.dump({'mcpServers': out}, f, ensure_ascii=False, indent=1)

print('PLUGINS=' + str(len(out)))
for n, e in out.items():
    cmd = e.get('command') or e.get('url') or '?'
    print(f'  - {n} | cmd={cmd} | args={len(e.get("args") or [])} | envKeys={list((e.get("env") or {}).keys())}')
