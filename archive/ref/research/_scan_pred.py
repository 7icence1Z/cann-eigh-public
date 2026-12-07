import re,sys,io
files = sys.argv[1:]
taint_re = re.compile(r'^\s*(?:const\s+)?(?:float|double)\s+([A-Za-z_]\w*)\s*=\s*(.*)$')
div_re   = re.compile(r'(?<![/*])/(?![/*=])|SqrtScalar\s*\(|sqrt\s*\(|tf_div|tf_inv|tf_sqrt|df_div|df_sqrt|Rsqrt|Reciprocal|kInvitPivGuard')
pred_re  = re.compile(r'\b(?:if|while)\s*\(|\?\s*[^:;]+:')
for f in files:
    lines = io.open(f, encoding='utf-8', errors='replace').read().split('\n')
    tainted = {}
    hits = []
    for i,l in enumerate(lines, 1):
        s = l.strip()
        if s.startswith('//'): continue
        m = taint_re.match(l)
        if m:
            name, rhs = m.group(1), m.group(2)
            if div_re.search(rhs):
                tainted[name] = i
        if pred_re.search(l) and ('if' in l or 'while' in l or '?' in l):
            for name,src in tainted.items():
                if re.search(r'\b'+name+r'\b', l):
                    hits.append((i, name, src, s[:150]))
                    break
    print('### %s  (%d lines, %d tainted vars, %d candidate predicates)' % (f, len(lines)-1, len(tainted), len(hits)))
    for h in hits:
        print('   L%-6d %-14s <-L%-6d %s' % (h[0], h[1], h[2], h[3]))