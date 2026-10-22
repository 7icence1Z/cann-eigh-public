#!/usr/bin/env python3
"""Validate VP-01 result schema and evidence files."""
import json
from pathlib import Path

root = Path('/home/wzh/go/verimode3/instances/VP-01')
repo = Path('/home/wzh/go/verimode3')
result = json.loads((root / 'result.json').read_text(encoding='utf-8'))
assert set(result) == {'vp', 'verdict', 'evidence', 'artifacts', 'cost_tokens_est', 'notes'}
assert result['vp'] == 'VP-01'
assert result['verdict'] in {'PASS', 'FAIL', 'INCONCLUSIVE'}
assert isinstance(result['evidence'], list) and result['evidence']
assert isinstance(result['artifacts'], list) and result['artifacts']
assert isinstance(result['cost_tokens_est'], int) and result['cost_tokens_est'] >= 0
assert isinstance(result['notes'], str)
for item in result['artifacts']:
    assert (repo / item).is_file(), f'missing artifact: {item}'
for cap in (2, 4):
    data = json.loads((root / 'evidence' / f'concurrency-{cap}.json').read_text(encoding='utf-8'))
    assert data['concurrency'] == cap and data['total'] == 20
    assert len(data['requests']) == 20
    assert data['success'] == sum(bool(r['ok']) for r in data['requests'])
    print(f"cap={cap} n={data['total']} success={data['success']} p95_s={data['p95_s']} 429_requests={data['requests_with_429']}")
assert (root / 'notes.md').is_file()
print(f"result.json valid; verdict={result['verdict']}; artifacts={len(result['artifacts'])}; notes_lines={len((root / 'notes.md').read_text().splitlines())}")
