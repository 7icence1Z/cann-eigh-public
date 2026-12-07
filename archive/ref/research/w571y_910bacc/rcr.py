import csv, glob, os, hashlib, statistics
CH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chiro')
COLS = ['aiv_vec_total_cflt_ratio','aiv_vec_bankgroup_cflt_ratio','aiv_vec_bank_cflt_ratio',
        'aiv_vec_resc_cflt_ratio','aiv_vec_mte_cflt_ratio','aiv_vec_wait_ratio',
        'aiv_mte2_wait_ratio','aiv_mte3_wait_ratio']
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None
seen=set(); out=[]
for p in sorted(glob.glob(os.path.join(CH,'*ResourceConflictRatio.csv'))):
    h=hashlib.sha256(open(p,'rb').read()).hexdigest()
    if h in seen: continue
    seen.add(h)
    rows=list(csv.DictReader(open(p,newline='')))
    aiv=[r for r in rows if num(r.get('aiv_time(us)')) is not None]
    if not aiv: continue
    clk=statistics.median(num(r['aiv_total_cycles'])/num(r['aiv_time(us)']) for r in aiv)
    name=os.path.basename(p).replace('ResourceConflictRatio.csv','').rstrip('_')
    rec={'name':name,'n':len(aiv),'clk':clk}
    for c in COLS:
        v=[num(r.get(c)) for r in aiv]; v=[x for x in v if x is not None]
        if v: rec[c]=(sum(v)/len(v), min(v), max(v))
    out.append(rec)
print('| run | AIV rows | clock | ' + ' | '.join(c.replace('aiv_','').replace('_ratio','') for c in COLS) + ' |')
print('|' + '---|'*(len(COLS)+3))
for r in out:
    cells=[r['name'], str(r['n']), '%d MHz'%r['clk']]
    for c in COLS:
        v=r.get(c); cells.append('—' if not v else '%.4f'%v[0])
    print('| ' + ' | '.join(cells) + ' |')
print()
for r in out:
    print('**%s** (%d rows, %d MHz)'%(r['name'],r['n'],r['clk']))
    for c in COLS:
        v=r.get(c)
        if v: print('  %-28s mean %.6f  min %.6f  max %.6f'%(c.replace('aiv_',''),v[0],v[1],v[2]))
