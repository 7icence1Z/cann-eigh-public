#!/usr/bin/env python3
"""VP-01 load probe. Every model call goes through gate.lease.chat/acquire/release."""
import concurrent.futures
import importlib.util
import json
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path('/home/wzh/go/verimode3')
OUT = Path('/home/wzh/go/verimode3/instances/VP-01/evidence')
spec = importlib.util.spec_from_file_location('vm3_lease', ROOT / 'gate/lease.py')
lease = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lease
spec.loader.exec_module(lease)

cfg = lease.load_channels()
channel_template = next(c for c in cfg['channels'] if c['name'] == 'gemini')
raw_lock = threading.Lock()
raw_attempts = []
thread_state = threading.local()
original_chat_once = lease.chat_once

def observed_chat_once(chan, prompt, max_tokens=None):
    t0 = time.monotonic()
    ok, text, code = original_chat_once(chan, prompt, max_tokens)
    item = {'channel': chan['name'], 'tag': getattr(thread_state, 'tag', ''), 'code': code, 'ok': bool(ok),
            'elapsed_s': round(time.monotonic() - t0, 4)}
    with raw_lock:
        raw_attempts.append(item)
    return ok, text, code

lease.chat_once = observed_chat_once

for cap in (2, 4):
    attempts_before = len(raw_attempts)
    start = threading.Barrier(20)
    def request(i):
        # Each worker receives the tested cap; acquire/release still use the shared SQLite lease.
        chan = dict(channel_template)
        chan['_group_cap'] = cap
        chan['max_inflight'] = cap
        chan['timeout_sec'] = 40
        chan['retries'] = 3
        start.wait(timeout=60)
        t0 = time.monotonic()
        tag = f'VP-01-c{cap}-{i:02d}'
        thread_state.tag = tag
        ok, text, code = lease.chat(chan, 'Reply exactly OK.', max_tokens=64,
                                    tag=tag, wait_sec=600)
        return {'id': i, 'ok': bool(ok), 'final_code': int(code),
                'elapsed_s': round(time.monotonic() - t0, 4),
                'response_chars': len(text), 'error_excerpt': '' if ok else str(text)[:180]}

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(request, range(20)))
    duration = round(time.time() - started, 3)
    these_raw = raw_attempts[attempts_before:]
    latencies = sorted(r['elapsed_s'] for r in results)
    p95 = latencies[math.ceil(0.95 * len(latencies)) - 1]
    success = sum(r['ok'] for r in results)
    e429_attempts = sum(a['code'] == 429 for a in these_raw)
    requests_with_429 = sum(any(a['code'] == 429 and a['tag'] == f"VP-01-c{cap}-{r['id']:02d}"
                                 for a in these_raw) for r in results)
    summary = {
        'vp': 'VP-01', 'channel': 'gemini', 'same_source_group': 'gemini-7790',
        'concurrency': cap, 'total': len(results), 'success': success,
        'success_rate': round(success / len(results), 4), 'p95_s': round(p95, 4),
        'max_s': round(max(latencies), 4), 'duration_s': duration,
        'http_429_attempts': e429_attempts, 'requests_with_429': requests_with_429,
        'http_429_request_rate': round(requests_with_429 / len(results), 4),
        'http_attempts_total': len(these_raw),
        'http_429_attempt_rate': round(e429_attempts / max(1, len(these_raw)), 4),
        'attempts': these_raw, 'requests': results,
    }
    (OUT / f'concurrency-{cap}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('concurrency','total','success','success_rate','p95_s','max_s','duration_s','http_429_attempts','requests_with_429','http_429_request_rate','http_attempts_total','http_429_attempt_rate')}, ensure_ascii=False))
