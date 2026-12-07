import io, os, hashlib
src=io.open("var_orig/linalg_eigh.cpp",encoding="utf-8",newline="").read()
L=src.split("\n")
# 校验锚点（1-based 行号 -> idx-1）
assert L[6893].strip()=="if (sub == 0) {", repr(L[6893])
assert L[7573].strip()=="if (n > 100) {", repr(L[7573])
assert L[7609].strip()=="if (gmQ[pick * n + c] < 0.0f)", repr(L[7609])

# 从后往前插入，保持索引有效
L[7609:7611] = ["                if (gmQ[pick * n + c] < 0.0f) {",
                "                    HsProbeAdd(0, 1);   // [probe] sign flip count",
                "                    for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];",
                "                }"]
L[7574] = ("                HsProbeAdd(1, 1);   // [probe] cores entering the n>100 clear branch\n"
           "                if (!HsNoZeroLoop()) {\n"
           "                " + L[7574].strip() + "\n"
           "                }\n"
           "                HsProbeAdd(2, n * n);   // [probe] scalar GM clears issued")
L.insert(6894, "        AscendC::HsProbeAdd(3, (long long)AscendC::HsUbTouchedMask());   // [probe] touched-mask after tridiag")
os.makedirs("var_probe",exist_ok=True)
io.open("var_probe/linalg_eigh.cpp","w",encoding="utf-8",newline="").write("\n".join(L))
print("var_probe md5", hashlib.md5(open("var_probe/linalg_eigh.cpp","rb").read()).hexdigest(), "lines", len(L))
