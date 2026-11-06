# W385 · n=64 四精度向量原语 Tier-1 重写（基于 w372，平台 12/12）

**一句话**：`w372-leaf-only` + 只有 `QvAdd/QvSub/QvMul` 的 Tier-1 改造
（4 limb 平面打包 / 一次 4 列 / 每函数 1 条 barrier / 生成器改造）。
标量算子 DAG 一字未改。n=64 向量指令 **6 235 434 → 2 042 202（3.05×）**，
逐位不变（27/27 config + 全部指定点 `#Vdiff=#Wdiff=0`）。

**为什么不用 w383 做底**：w383 在 tc2(n=64) 真机 Runtime Error，嫌疑是它把
DELTAB planar 镜像从 `gtile` 的 `4k+2n+72` 切出来（语义重叠，hostsim 越界检查
看不见）。w385 **不做任何 UB carve**、不碰世俗方程，唯一改动就是 `qbFloats`
一个字面量（见下）。

## 一、改了什么

1. **四列一趟**：n=64 的 UB 映射从 limb 步长 64 改为 4 limb 平面 × 256 float
   （`V,U,B,P,R` 各 1024 float，lane 组 = 64 列）。`W` 成为原语参数，同一份生成
   代码既跑 4 列（`W=256`）也跑 `act%4` 尾巴（`W=64`）：
   `QvMul` 调用 6045→1787、`QvSub` 2015→575、`QvAdd` 4030→2590。
2. **barrier**：每依赖层一条（`QvMul` 293 条）→ 每函数入口 1 条；pipe barrier
   总数 2 141 945 → 4 952。依据是同文件 `Process()` 里已被真机验证的
   `Muls(acc,row,1.0f)/Axpy(row,v)/Axpy(row,u)/Axpy(acc,row,-1.0f)` 连续依赖无
   barrier。**跨流水（标量↔向量）`SetFlag/WaitFlag` 一个没动。**
3. `generate_qvec.py` 是源头（`python generate_qvec.py` 重发 `qvec_w385.h`），
   `work/w385/mk_w385.py` 负责拼进 kernel。

## 二、UB footprint vs w372（唯一差异）

| 项 | w372 | w385 | Δ |
|---|---:|---:|---:|
| `qbFloats`(n==64) | 23 680 | 45 568 | **+21 888 float = +87 552 B** |
| 其中 矩阵 4 plane | 16 384 | 16 384 | 0 |
| 其中 `V,U,B,P,R` | 1 280 | 5 120 | +3 840 |
| 其中 Qv scratch(94 slot) | 6 016 | 24 064 | +18 048 |
| 入口守卫合计 | 98 016 B | 185 568 B | 余量 2 848 B |

- **不加 TBuf、不 carve 别人的区域、不动 workspace**：全部在已存在的 `tQb`
  里，`pipe.InitBuffer(tQb, qbFloats*4)` 自动变大；入口守卫表达式一字未改
  （`(...)>EIGH_UB_USABLE` 仍成立）。
- 4 列批处理的工作集天然是 4 倍：想再省只能降列数（2 列 +7 296 float、
  预测 ~91 ms；3 列 +14 592、~79 ms）。

## 三、为什么逐位安全

标量 DAG 与 w372 完全相同（同公式、同操作数顺序、同常量）。四列合并是纯
element-wise（任一条指令内无 lane 交叉），loop-1 的 `U += P` 仍按 `j` 升序
**逐列**发出，归约顺序未动；尾巴路径是同样算术、`W=64`。

## 四、实测（hostsim，n=64 b=1 seed=1）

| | w372 | w385 | |
|---|---:|---:|---|
| 向量指令 | 6 235 434 | 2 042 202 | 3.05× 少 |
| lane 运算量 | 399 038 976 | 399 134 208 | 持平 +0.02 % |
| pipe barrier | 2 141 945 | 4 952 | 433× 少 |
| 标量访问 | 1 146 183 | 1 146 183 | 不变 |
| 预测 ms（16.6 ns/指令） | 103.5（实测 142 总） | **33.9（预测 72 总）** | |

## 五、验证

- 与 w372 `--bitcmp`：27/27 config `maxdV=maxdW=0`、`#Vdiff=#Wdiff=0`
  （`work/w385/bc_vs372.log`）；另 n=64 b=1 u0/u1、b=2 u1、b=4、seed
  1/7/999/12345、n=128、`blocks=40` 全 EXACT。
- `presubmit.py --expect=12 --expect-plat=8`：题面 12/12、平台代理 8/12
  （本目录一遍，strip 后的包又一遍）。
- 包：`work/w385/w385-qv-tier1.zip`。

## 六、待真机

1. barrier 删除本地不可验证（`PipeBarrier` 空实现），须一次冒烟。
2. UB 余量 2 848 B（历史 w372 是 90 400 B 余量），是本轮唯一变大的开销。
3. n=64 之外路径完全没动（n<=50 走 UB 小路径；n>64 不用 `Qv*`）。
4. 72 ms 是模型预测（hostsim 把向量/标量都按 1 拍/元素计），不是实测。
