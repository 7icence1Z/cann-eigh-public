# 判据 3：防御性断言（可直接落地的补丁提案）

## 前提：kernel 侧拿不到运行期 dtype

- 核函数入口签名（`submit/code/op_kernel/linalg_lstsq.cpp:321-329`）：
  `linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals, GM_ADDR workspace, GM_ADDR tiling)`
  —— 只有裸指针与 tiling 缓冲区，没有 `gert::Tensor`/`ge::DataType`。
- dtype 在 kernel 侧只是**编译期模板参数** `template <typename DT_A>`（同文件 :25、:317），
  Init 里只能拿到 `(__gm__ DT_A *)` 的强制转换（:38-39）。
- 结论：**运行期 dtype 校验只能放在 host `TilingFunc`**；kernel 侧只能做编译期静态断言
  （以及可选的、由 host 写入 tiling 的 `dtypeCode` 二次比对）。

## 补丁 A（host，`op_host/linalg_lstsq.cpp`，插在 :18-21 之后、:28 `ASCENDC_TPL_SEL_PARAM` 之前）

```cpp
        // ---- 防御 1：dtype 必须与 tiling key 声明（C_DT_FLOAT）一致 ----
        const gert::Tensor *tensor_A = context->GetRequiredInputTensor(0);
        const gert::Tensor *tensor_B = context->GetRequiredInputTensor(1);
        ge::DataType dtype_A = tensor_A->GetDataType();
        ge::DataType dtype_B = tensor_B->GetDataType();
        if (dtype_A != ge::DT_FLOAT || dtype_B != ge::DT_FLOAT) {
            // 不允许静默走 float 分支：bf16 会被 sizeof(float) 语义读成 2 倍长度
            ASCENDC_OP_LOGE(context, "LinalgLstsq expects DT_FLOAT, got A=%d B=%d",
                            static_cast<int>(dtype_A), static_cast<int>(dtype_B));
            return ge::GRAPH_FAILED;   // 不返回 SUCCESS，避免带着错误 dtype 下发 kernel
        }
        // ---- 防御 2：字长/元素数/字节数三者自洽 ----
        const size_t elem_A = static_cast<size_t>(tensor_A->GetShapeSize());
        const size_t bytes_A = static_cast<size_t>(tensor_A->GetSize());
        const size_t esz_A = static_cast<size_t>(ge::GetSizeByDataType(dtype_A));
        if (esz_A != sizeof(float) || bytes_A != elem_A * sizeof(float)) {
            ASCENDC_OP_LOGE(context, "LinalgLstsq A size mismatch: elem=%zu bytes=%zu esz=%zu",
                            elem_A, bytes_A, esz_A);
            return ge::GRAPH_FAILED;
        }
        // ---- 防御 3（可选）：把 dtypeCode 写进 tiling，供 kernel 二次比对 ----
        // tiling->reserved0 = static_cast<uint32_t>(dtype_A);
```

说明：`ASCENDC_OP_LOGE` 若当前宿主版本不可用，可退化为 `OP_LOGE(context->GetNodeName(), ...)`
或 `std::printf`；断言语义不变（返回 `ge::GRAPH_FAILED` 是硬要求）。

## 补丁 B（kernel，`op_kernel/linalg_lstsq.cpp`，:25 类定义之后）

```cpp
template <class DT_A>
class KernelLinalgLstsq {
    // 编译期闸门：DT_A 必须是 4 字节（float）；bf16/half 会在这里直接编译失败
    static_assert(sizeof(DT_A) == sizeof(float),
                  "LinalgLstsq kernel only supports float; bf16/half would be mis-sized");
public:
```

并在 Init 里加运行期二次校验（仅当补丁 A 的防御 3 启用）：

```cpp
    // tiling 里的 dtypeCode 必须是 C_DT_FLOAT(=0)，否则拒绝执行（不写输出）
    if (dtypeCode != 0u) { return; }
```

## 当前状态（机器扫描，见 `07_guard_scan.json`）

```json
"guard_present": {
  "host_dtype_check": false,
  "host_non_success_return": false,
  "kernel_compile_time_sizeof_assert": false,
  "verdict": "MISSING"
}
```

即：**当前 `submit/code` 三处防御全部缺失**（补丁未应用；本实例只写 instances/L-09/，不改提交源）。
复现：`python3 instances/L-09/evidence/scripts/check_dtype_guard.py`（exit=1 表示缺失）。
