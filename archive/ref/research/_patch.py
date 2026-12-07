import io
doc=r'D:\cann2026\ref\research\W571y_SELFIMMOLATE_PREDICATE_SWEEP.md'
t=io.open(doc,encoding='utf-8').read()
n40=t.count('40 条签名')
t=t.replace('40 条签名','41 条签名')
t=t.replace('全部 40 条签名','全部 41 条签名')
t=t.replace("**L5545** vs **L5559**、**L528/(5332,5362)**","**L5545** vs **L5559**、**L5332/L5362**")
old="S38  'if \\(M1DSmAbs\\(eS\\[L - 1\\]\\) <= kQlDeflTau'"
new=old.replace("S38  '","S38  '")+"\nS39  'tf_abs\\(q\\.h\\) < 1\\.0e-30f'   # R1 判据①\nS40  'if \\(q\\.h\\.hi < 0\\.0f\\) \\+\\+count;'  # R1 判据②"
assert old in t
t=t.replace(old,new)
io.open(doc,'w',encoding='utf-8',newline='\n').write(t)
raw=open(doc,'rb').read()
print('40条 counts patched:',n40,'| BOM',raw[:3]==b'\xef\xbb\xbf','| lines',raw.count(b'\n'),'| bytes',len(raw))
for k in ['§0','§1','§2','§3','§4','§5','§6','§7','7.3','7.4','S39','S40']:
    print(k, t.count(k))