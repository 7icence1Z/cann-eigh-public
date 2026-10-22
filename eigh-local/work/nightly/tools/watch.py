import sys, json
sys.path.insert(0,'/home/wzh/go/cannjudge/eigh/work/nightly')
import dsh_client as D
sid = sys.argv[1]
h = D.history(sid, limit=int(sys.argv[2]) if len(sys.argv)>2 else 250, max_chars=600)
evs=[ev.get('event',{}) for ev in h.get('events',[])]
nd=sum(1 for e in evs if e.get('type')=='tool/dispatch')
print("events:", len(evs), "tool/dispatch:", nd)
for e in evs[-10:]:
    t=e.get('type'); d=e.get('data',{})
    if t=='assistant/message':
        for b in (d.get('message',{}).get('content') or []):
            if b.get('type')=='tool-call': print('  CALL', b.get('name'), str(b.get('arguments'))[:130])
            elif b.get('type')=='text': print('  TEXT', (b.get('text') or '')[:350])
    elif t=='tool/result':
        for b in (d.get('message',{}).get('content') or []):
            print('  RES', json.dumps(b,ensure_ascii=False)[:200])
    else: print(' ',t, json.dumps(d,ensure_ascii=False)[:220])
