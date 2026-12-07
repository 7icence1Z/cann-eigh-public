import io
p=r"D:\cann2026\ref\research\w571y_ublayout\kernel_operator.h"
s=io.open(p,encoding="utf-8",newline="").read().replace("\r\n","\n")
a="    int64_t  elems;       // Get<T>() \u65f6\u7684\u5143\u7d20\u6570\uff08-1 = \u8fd8\u6ca1 Get\uff09"
assert a in s
s=s.replace(a,"    int64_t  slack;       // \u8d85\u51fa registered \u7684 slack \u5b57\u8282\uff08std::vector \u591a\u5206\u914d\u7684\u90a3\u6bb5\uff09\n"+a,1)
b="            m.elems     = -1;"
assert b in s
s=s.replace(b,"            m.slack     = (int64_t)((size_t)(b.store_.size() - (size_t)b.off_) * sizeof(float) - (size_t)m.registered);\n"+b,1)
io.open(p,"w",encoding="utf-8",newline="").write(s.replace("\n","\r\n"))
print("ok")
