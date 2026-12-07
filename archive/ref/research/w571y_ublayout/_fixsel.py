import io
p="ubprobe.py"
s=io.open(p,encoding="utf-8").read()
s=s.replace('''           "-I", str(SHIM), "-I", str(vardir), str(host), "-o", str(d / "p.exe"), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=e)''',
'''           "-I", str(SHIM), "-I", str(vardir), str(host), "-o", str(d / "p.exe"), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")''')
io.open(p,"w",encoding="utf-8",newline="").write(s)
