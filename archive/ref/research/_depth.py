import io
p=r"D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp"
src=io.open(p,encoding="utf-8").read().splitlines()
def clean(s):
    out=[];i=0;instr=False
    while i<len(s):
        c=s[i]
        if instr:
            if c=="\\": i+=2; continue
            if c=='"': instr=False
            i+=1; continue
        if c=='"': instr=True; i+=1; continue
        if c=='/' and i+1<len(s) and s[i+1]=='/': break
        out.append(c); i+=1
    return "".join(out)
# depth BEFORE the line executes, relative to function body start (line 4531)
depth=0
targets={4531,4654,4659,4660,4738,4740,4741,4748,4749,4826,4827,4862,4865,4867,4912,4945}
for ln in range(4530, 4980):
    s=clean(src[ln])
    before=depth
    for ch in s:
        if ch=='{': depth+=1
        elif ch=='}': depth-=1
    if (ln+1) in targets:
        print(f"line {ln+1:5d} depth_before={before:2d} depth_after={depth:2d} | {src[ln][:88]}")
