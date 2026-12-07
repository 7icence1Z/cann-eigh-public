import io, os, hashlib
src=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read()
lines=src.split("\n")
print("len",len(lines),"last repr",repr(lines[-1]))
assert lines[7573].strip()=="if (n > 100) {", repr(lines[7573])
assert lines[7574].strip().startswith("for (int64_t z = 0; z < n * n; ++z)"), repr(lines[7574])
assert lines[7609].strip()=="if (gmQ[pick * n + c] < 0.0f)", repr(lines[7609])
assert lines[7610].strip().startswith("for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];"), repr(lines[7610])
lines[7609:7611] = ["                if (gmQ[pick * n + c] < 0.0f) {",
                    "                    HsProbeAdd(0, 1);   // [probe] sign flip count",
                    "                    for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];",
                    "                }"]
lines[7574] = ("                HsProbeAdd(1, 1);   // [probe] cores entering the n>100 clear branch\n"
               "                if (!HsNoZeroLoop()) {\n"
               "                " + lines[7574].strip() + "\n"
               "                }\n"
               "                HsProbeAdd(2, n * n);   // [probe] scalar GM clears issued")
os.makedirs("var_probe", exist_ok=True)
io.open("var_probe/linalg_eigh.cpp","w",encoding="utf-8",newline="").write("\n".join(lines))
for tag,path in (("var_orig","var_orig/linalg_eigh.cpp"),("var_probe","var_probe/linalg_eigh.cpp")):
    print(tag, hashlib.md5(open(path,"rb").read()).hexdigest(), os.path.getsize(path))
