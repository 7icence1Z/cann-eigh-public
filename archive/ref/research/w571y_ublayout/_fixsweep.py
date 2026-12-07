import io
p="_sweep.py"
s=io.open(p,encoding="utf-8").read()
s=s.replace('sc=U.score(A,W,V)[0]','sc=U.score(A,W,V)[0][0]')
s=s.replace('"%.2f"%sc','"%.2e"%sc')
io.open(p,"w",encoding="utf-8",newline="").write(s)
