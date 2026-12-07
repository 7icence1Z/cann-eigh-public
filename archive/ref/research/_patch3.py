import io,os,hashlib
doc=r'D:\cann2026\ref\research\W571y_SELFIMMOLATE_PREDICATE_SWEEP.md'
t=io.open(doc,encoding='utf-8').read()
old="""| `D:\\cann2026\\ref\\research\\_tbl7.md`、`_alias.md` | 渲染中间产物 |"""
new="""| `D:\\cann2026\\ref\\research\\_tbl7.md`、`_tbl_red.md`、`_alias.md` | 渲染中间产物（§7.4 / §7.3 / §7.1） |
| `D:\\cann2026\\ref\\research\\_splice.py`、`_patch*.py` | 把上面几块机械拼进本文件并校正计数（防止手抄行号） |"""
assert old in t
t=t.replace(old,new)
io.open(doc,'w',encoding='utf-8',newline='\n').write(t)
raw=open(doc,'rb').read()
print('BOM',raw[:3]==b'\xef\xbb\xbf','| lines',raw.count(b'\n'),'| bytes',len(raw),'| md5',hashlib.md5(raw).hexdigest()[:8])
for f in ['_scan_pred.py','_sites.py','_gen7.py','_sites_all.json','_tbl7.md','_tbl_red.md','_alias.md','_splice.py','_patch.py','_patch2.py']:
    p=os.path.join(r'D:\cann2026\ref\research',f)
    print(f, os.path.exists(p))