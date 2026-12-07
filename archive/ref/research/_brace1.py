import io
p=r"D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp"
src=io.open(p,encoding="utf-8").read().splitlines()
# find function M1DN2Solve start and end by brace matching from line 4531
def brace_delta(s):
    # crude: strip // comments and strings
    out=[];i=0;instr=False
    while i<len(s):
        c=s[i]
        if instr:
            if c=='\\': i+=2; continue
            if c=='"': instr=False
            i+=1; continue
        if c=='"': instr=True; i+=1; continue
        if c=='/' and i+1<len(s) and s[i+1]=='/': break
        out.append(c); i+=1
    return ''.join(out)
depth=0
start=4530  # 0-based index of line 4531
d0=None
stack=[]
for ln in range(start, len(src)):
    line=brace_delta(src[ln])
    for ch in line:
        if ch=='{':
            depth+=1; stack.append((ln+1,depth))
        elif ch=='}':
            stack.pop()
            depth-=1
            if depth==0:
                print("M1DN2Solve ends at line", ln+1); raise SystemExit
