import io,re
p=r"D:\cann2026\ref\research\W571y_GET_910B_ACCESS.md"
raw=open(p,'rb').read()
t=raw.decode('utf-8')
print("bytes=",len(raw),"BOM=",raw[:3]==b'\xef\xbb\xbf',"chars=",len(t),"lines=",t.count("\n")+1)
s0=t[t.index("## §0"):t.index("## §1")]
print("S0 numbered items =",len(re.findall(r'(?m)^\d+\. ',s0)))
for tag in ["[查不到]","[假设]","[官方]","[代码]","[博客]","[电商页面]","[论文]"]:
    print(tag,"=",t.count(tag))
print("http links =",len(re.findall(r'https?://',t)))
print("pipe rows in 6.1.2 table =", s0.count("\n") )
# check §6.1.2 table row count
s6=t[t.index("#### 6.1.2"):t.index("#### 6.1.3")]
print("6.1.2 table data rows =",len([l for l in s6.split("\n") if l.startswith("| `")]))
s66=t[t.index("#### 6.1.6"):t.index("### 6.2")]
print("6.1.6 table data rows =",len([l for l in s66.split("\n") if l.startswith("| `")]))
