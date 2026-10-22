// eigh.cpp —— 算子原型注册（Ascend C 自定义算子）
// 语义契约见 /home/wzh/go/cannjudge/eigh/docs/集成-接口与目录契约.md §2
#include "register/op_def_registry.h"

namespace ops {
class Eigh : public OpDef {
public:
    explicit Eigh(const char* name) : OpDef(name) {
        // 输入：A [*, n, n] float32（实对称；仅 UPLO 指定三角有效）
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        // 属性：UPLO —— "L"(默认) / "U"
        this->Attr("uplo").AttrType(OPTIONAL).String("L");
        // 输出：eigenvalues [*, n]（非降序）、eigenvectors [*, n, n]（按列存）
        this->Output("eigenvalues").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("eigenvectors").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});

        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Eigh);
}  // namespace ops
