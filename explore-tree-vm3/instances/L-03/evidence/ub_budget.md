# L-03 · UB 总占用核算（mN=384 / mK=64 / mMp=768）

## 结论

**假设被证伪（verdict=FAIL）**：7 个 InitBuffer 合计 **135392 B = 132.22 KiB**，
低于 Ascend910B1 的 UB 容量 **196608 B = 192 KiB**，余量 **61216 B = 31.136%**。
即使按泛化 `Ascend910B.ini` 的 262144 B（256 KiB）计算，余量也有 48.352%。
两种容量取值下均未超限 ⇒ “InitBuffer 因 UB 总和超限而失败”不成立。

## 公式与实际 InitBuffer 的逐项对应

公式：`8*mN*4+32 + 8*mN*4+32 + 4*(mMp*4+32) + (mN*mK+7)/8*32+32`

| buffer | 源码行（submit/code/op_kernel/linalg_lstsq.cpp） | 表达式 | 字节 @384/64/768 |
|---|---|---|---|
| tRow | 58 | `((R*mN+7u)&~7u)*sizeof(float)+32u` | 12320 |
| tT | 59 | `(alignUp8(R)*mN)*sizeof(float)+32u` | 12320 |
| tCol | 60 | `mMp*sizeof(float)+32u` | 3104 |
| tC | 61 | `mMp*sizeof(float)+32u` | 3104 |
| tV | 62 | `mMp*sizeof(float)+32u` | 3104 |
| tX | 63 | `mMp*sizeof(float)+32u` | 3104 |
| tSol | 64 | `(mN*mK+7u)/8u*32u+32u` | 98336 |
| **合计** | 7 个（无第 8 个） | | **135392** |

R=8，sizeof(float)=4，mMp=alignUp8(768)=768。

## 容量来源（host GetCoreMemSize 路径）

- 调用点：`submit/code/op_host/linalg_lstsq.cpp:13-14`
  `uint64_t ub_size; platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);`
  （当前代码取了值但未打印；本核算取其数据源字段。）
- 数据源：`/home/wzh/go/ascend/cann-9.0.0/x86_64-linux/data/platform_config/Ascend910B1.ini:55`
  `ub_size=196608`；`libplatform.so` 内含 `ub_size` 字段名（`strings` 实测）。
- 平台选择：OpDef `AddConfig("ascend910b")`，libtiling_api 默认 `Ascend910B1`；
  910B1/B2/B3/B4 的 ini 均为 `ub_size=196608`；泛化 `Ascend910B.ini` 为 262144。

## 余量

| 容量档 | ub_bytes | free_bytes | margin |
|---|---|---|---|
| Ascend910B1/B2/B3/B4 | 196608 | 61216 | 31.136% |
| Ascend910B（泛化） | 262144 | 126752 | 48.352% |

每个 buffer 已带 +32B 余量（7 个共 224B）；剩余 61.2 KiB 足以吸收 TPipe/TBuf
的 32B 对齐与元数据开销，故“边界擦线”也不成立。

## 复现

```bash
mkdir -p /tmp/vm3-L-03/lstsq
cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} /tmp/vm3-L-03/lstsq/
cd /home/wzh/go/verimode3
python3 instances/L-03/evidence/calc_ub_budget.py | tee instances/L-03/evidence/calc_ub_budget.log
```
