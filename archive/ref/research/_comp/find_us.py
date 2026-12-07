import json, urllib.request, math
def fetch(u):
    r=urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0','Accept':'application/json'})
    return json.loads(urllib.request.urlopen(r,timeout=40).read().decode('utf-8'))
rows={};tb={};page=1
while True:
    j=fetch('https://cannjudge.cn/api/problems/6ae1a7d01dac5d235b315a19/ranking?page=%d&size=25'%page)
    rs=j.get('rows') or []
    for r in rs: rows[r['submission_id']]=r
    for tc in (j.get('testcases') or []): tb[tc['id']]=tc
    if not rs or page>=(j.get('pages') or 1): break
    page+=1
tcid=[t['id'] for t in sorted(tb.values(),key=lambda x:x['ID'])]
ok=[r for r in rows.values() if r.get('status')=='Pass']
ok.sort(key=lambda r:-(r.get('score') or 0))
print('total submissions parsed:',len(rows),' pass:',len(ok))
for r in ok:
    n=r['team']['team_name']
    if 'Illll' in n or 'U-I' in n:
        tm={x['testcase_id']:x['time'] for x in (r.get('result') or [])}
        print('FOUND rank=%s team=%s score=%.2f submit=%s'%(r['rank'],n,r['score'],r['create_time']))
        for i,t in enumerate(tcid):
            print('   c%-2d time=%-10s tbest=%-10s ratio=%.2f'%(i+1,tm.get(t),tb[t]['tbest'],(tm.get(t) or 0)/tb[t]['tbest'] if tb[t]['tbest'] else 0))
print()
print('=== ranks 14-50 (score, GEO, sum_s) ===')
for r in ok[13:]:
    tm={x['testcase_id']:x['time'] for x in (r.get('result') or [])}
    rs=[tm[t]/tb[t]['tbest'] for t in tcid if t in tm and tb[t]['tbest']]
    g=math.exp(sum(math.log(x) for x in rs)/len(rs)) if rs else float('nan')
    print('%-3d %-24s %6.2f  GEO=%6.2f  sum=%8.2fs'%(r['rank'],r['team']['team_name'][:24],r['score'],g,sum(tm.get(t,0) for t in tcid)/1000))
