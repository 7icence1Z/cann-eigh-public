import io, os, re, hashlib
src = io.open("var_orig/linalg_eigh.cpp", encoding="utf-8", newline="").read()
lines = src.split("\n")

# 1) 找出所有 __aicore__ 定义，定位函数体第一个 '{'
defs = []
for i, l in enumerate(lines):
    st = l.strip()
    if l.startswith("__aicore__") and "(" in l:
        # 函数名 = 第一个 '(' 前最后一个标识符
        j = i
        buf = ""
        while j < len(lines) and "(" not in lines[j]:
            j += 1
        head = lines[i][:lines[i].index("(")] if "(" in lines[i] else lines[i]
        m = re.search(r"([A-Za-z_]\w*)\s*$", head)
        if not m:
            continue
        name = m.group(1)
        # 跳过前向声明（该行以 ';' 结尾）
        if st.endswith(";"):
            continue
        # 从 '(' 开始扫描括号匹配，之后找 '{'
        depth = 0; k = i; ok = False; pos = None
        text_off = 0
        for k in range(i, min(i + 40, len(lines))):
            seg = lines[k]
            for c in range(len(seg)):
                ch = seg[c]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "{" and depth == 0:
                    ok = True; pos = (k, c); break
                elif ch == ";" and depth == 0:
                    break
            if ok or (depth == 0 and ";" in seg and k > i):
                break
        if not ok:
            continue
        defs.append((name, pos[0], pos[1]))
print("tagged defs:", len(defs))
names = [d[0] for d in defs]
print("dups:", [n for n in set(names) if names.count(n) > 1])

# 2) 按 (line, col) 从后往前插入
edits = sorted(defs, key=lambda t: (t[1], t[2]), reverse=True)
for name, li, ci in edits:
    seg = lines[li]
    assert seg[ci] == "{", (name, seg)
    rest = seg[ci+1:]
    lines[li] = seg[:ci+1] + ' AscendC::HsFnHit("%s");' % name + rest
os.makedirs("var_fns", exist_ok=True)
io.open("var_fns/linalg_eigh.cpp","w",encoding="utf-8",newline="").write("\n".join(lines))
print("var_fns md5", hashlib.md5(open("var_fns/linalg_eigh.cpp","rb").read()).hexdigest())
