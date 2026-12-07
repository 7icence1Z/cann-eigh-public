import io
p="ubprobe.py"
s=io.open(p,encoding="utf-8").read()
# build() 里那个不该带 env=e
i=s.index("def build("); j=s.index("def selftest_poison(")
head=s[i:j].replace(', env=e)',')')
s=s[:i]+head+s[j:]
# run() 里的必须带
i=s.index("def run("); j=s.index("def parse_ub(")
body=s[i:j]
assert 'env=e)' not in body
body=body.replace('cmd = [str(exe)','cmd = [str(exe)').replace('r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")','r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=e)')
s=s[:i]+body+s[j:]
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("build ok:", 'env=e)' not in s[s.index("def build("):s.index("def selftest_poison(")])
print("run ok:", 'env=e)' in s[s.index("def run("):s.index("def parse_ub(")])
