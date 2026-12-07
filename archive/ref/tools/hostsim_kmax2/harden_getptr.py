# -*- coding: utf-8 -*-
"""让 hostsim 复现 CANN 9.0 的真实约束：device 侧 GlobalTensor 没有 GetPtr()。

2026-10-29 w475 真机 Compile Error（`no member named 'GetPtr' in AscendC::GlobalTensor<float>`）
在本地 12/12 全过，因为 hostsim 的 GlobalTensor 有这个成员。此后：
  - GlobalTensor::GetPtr() 改为 = delete（内核代码一用就编不过）
  - hostsim 内部改用自由函数 HsRaw()，LocalTensor/GlobalTensor 都支持
幂等：可重复运行。
"""
import io
import re
import sys

P = r"D:\cann2026\tools\hostsim\kernel_operator.h"
src = io.open(P, encoding="utf-8").read()
orig = src

# ---- 1. 加 HsRaw 自由函数（放在 LocalTensor 定义之后，保证两个类都已声明）
HELPER = """
// [2026-10-29] hostsim 内部取裸指针用（真机上 GlobalTensor 没有 GetPtr()）。
template <typename T> inline T* HsRaw(const GlobalTensor<T>& t) { return t.p_; }
template <typename T> inline T* HsRaw(const LocalTensor<T>& t) { return t.p_; }
"""
if "inline T* HsRaw(" not in src:
    anchor = "// ---------------------------------------------------------------- 深拷贝"
    if anchor not in src:
        # 退回到「LocalTensor 类结束后」的标记
        anchor = None
    idx = src.find("class LocalTensor")
    assert idx > 0, "找不到 LocalTensor"
    # 找该类的收尾 "};"（第一个出现在 idx 之后、行首的 "};"）
    m = re.search(r"\n\};\n", src[idx:])
    assert m, "找不到 LocalTensor 结尾"
    ins = idx + m.end()
    src = src[:ins] + HELPER + src[ins:]
    print("STEP1 已插入 HsRaw()")

# ---- 2. GlobalTensor::GetPtr() -> = delete
old_g = """    void SetGlobalBuffer(T* p, int64_t n) { p_ = p; n_ = n; }
    T* GetPtr() const { return p_; }"""
new_g = """    void SetGlobalBuffer(T* p, int64_t n) { p_ = p; n_ = n; }
    // [2026-10-29] CANN 9.0 device 侧 GlobalTensor **没有** GetPtr()（w475 真机编译错）。
    //   故意 delete，让内核代码在本地就编不过；hostsim 内部请用 HsRaw()。
    T* GetPtr() const = delete;"""
if old_g in src:
    src = src.replace(old_g, new_g)
    print("STEP2 GlobalTensor::GetPtr -> = delete")
elif "GlobalTensor **没有** GetPtr()" in src:
    print("STEP2 已是 delete")
else:
    raise SystemExit("STEP2 未命中：GlobalTensor 的 GetPtr 行没找到")

# ---- 3. 把「类定义之外」的所有 X.GetPtr() 改成 HsRaw(X)
#   仅处理 GlobalTensor 类定义之后的部分，避免动类内部与 LocalTensor 定义
gpos = src.find("class GlobalTensor")
lpos = src.find("class LocalTensor")
lend_m = re.search(r"\n\};\n", src[lpos:])
assert gpos > 0 and lpos > gpos and lend_m
lend = lpos + lend_m.end()
tail = src[lend:]
pat = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.GetPtr\(\)")
tail2, k = pat.subn(r"HsRaw(\1)", tail)
src = src[:lend] + tail2
print(f"STEP3 类外 GetPtr 调用改写 {k} 处")

# ---- 4. 类内部（LocalTensor 定义体里）的 self.GetPtr() 若被使用，转 p_
if src != orig:
    io.open(P, "w", encoding="utf-8", newline="\n").write(src)
    print("已写回")
else:
    print("无变化")

# ---- 5. 自检
chk = io.open(P, encoding="utf-8").read()
assert "T* GetPtr() const = delete;" in chk
bad = [ln for ln in chk.splitlines() if ".GetPtr()" in ln and "delete" not in ln and "HsRaw" not in ln]
print("残留 .GetPtr() 行:", len(bad))
for ln in bad[:5]:
    print("   ", ln.strip()[:100])
