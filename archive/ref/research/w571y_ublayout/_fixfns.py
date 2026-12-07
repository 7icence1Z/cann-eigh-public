import io
p="_mkfns.py"
s=io.open(p,encoding="utf-8").read()
s=s.replace("""' HsFnHit("%s");'""", """' AscendC::HsFnHit("%s");'""")
io.open(p,"w",encoding="utf-8",newline="").write(s)
print('AscendC::HsFnHit' in s)
