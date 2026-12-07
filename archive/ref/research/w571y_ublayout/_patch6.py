import io
p="kernel_operator.h"
s=io.open(p,encoding="utf-8",newline="").read().replace("\r\n","\n")

a="    std::vector<float> store_;   // 统一按 float 分配；真实起点见 Base()（32B 对齐）"
b=("    // [w571y_ublayout] 用 new 出来且**永不释放**的 vector 承载 UB 数据：\n"
   "    //   原来的值语义 vector 在 kernel 返回时随 TBuf 一起析构，宿主侧事后再扫金丝雀就变成了\n"
   "    //   读已释放内存（实测 tQb 那块已被复用清零，得出假的『整块被写满』结论）。\n"
   "    //   改成裸指针 + 故意泄漏：生命周期覆盖到 main 的报表，内容与数值行为完全不变。\n"
   "    std::vector<float>* storeP_ = nullptr;   // 统一按 float 分配；真实起点见 Base()（32B 对齐）")
assert a in s; s=s.replace(a,b,1)

a2="    float* Base() { return store_.data() + off_; }"
b2="    float* Base() { return storeP_->data() + off_; }"
assert a2 in s; s=s.replace(a2,b2,1)

a3="            b.store_.assign((bytes + sizeof(float) - 1) / sizeof(float) + 16, fill);"
b3="            b.storeP_ = new std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float) + 16, fill);"
assert a3 in s; s=s.replace(a3,b3,1)

a4="        const uintptr_t raw = (uintptr_t)b.store_.data();"
b4="        const uintptr_t raw = (uintptr_t)b.storeP_->data();"
assert a4 in s; s=s.replace(a4,b4,1)

a5="        const size_t cap = (size_t)(b.store_.size() - (size_t)b.off_) * sizeof(float);"
b5="        const size_t cap = (size_t)(b.storeP_->size() - (size_t)b.off_) * sizeof(float);"
assert a5 in s; s=s.replace(a5,b5,1)

a6="            m.slack     = (int64_t)((size_t)(b.store_.size() - (size_t)b.off_) * sizeof(float) - (size_t)m.registered);"
b6="            m.slack     = (int64_t)((size_t)(b.storeP_->size() - (size_t)b.off_) * sizeof(float) - (size_t)m.registered);"
assert a6 in s; s=s.replace(a6,b6,1)

io.open(p,"w",encoding="utf-8",newline="").write(s.replace("\n","\r\n"))
print("ok")
