import io
p="ubprobe.py"
s=io.open(p,encoding="utf-8").read()
s=s.replace('text=True, encoding="utf-8", errors="replace")','text=True, encoding="utf-8", errors="replace", env=e)')
io.open(p,"w",encoding="utf-8",newline="").write(s)
print("env=e present:", "env=e)" in s)
