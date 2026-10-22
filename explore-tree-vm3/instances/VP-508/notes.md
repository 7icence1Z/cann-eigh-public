# VP-508 · g08-fullff（整链 two-float QR）— 笔记

**底**：`work/W20-V228-colscale-lastslot/code`（kernel md5 实测 `9bc6c9bbe9a8c5cebe7b99206bc5a031`，与门槛一致）。
**产物**：`work/W23-V508-fullff/code`（6 文件全量 cp，实际只改 `op_kernel/linalg_lstsq.cpp`）。
**结论**：**verdict=PASS**。两 shape `bad_sol=0 / bad_res=0`；nk-1 的 err/lim 降 **125x / 15x**；无非 nk-1 元素匹配→不匹配翻转。

## 一、改法（J1/J2）

1. **J1**：删掉 V228 的「列均衡 + 只置 nk-1=0」块（底 L334-338），列均衡 `s_j` 缩放保留。`diff_J1_only.patch` 只命中 3 行删除。
2. **新增 DF 原语**（`tsum_add` 之后）：`twoSum / quickTwoSum / twoProd(Dekker split=4097) / dfAdd / dfSub / dfMul / dfDiv / dfSqrt`。
   `(hi, lo)` 两个 f32 ⇒ ~48 bit 尾数；`dfSqrt` 用 `nh=sqrt(a)` + `(a-nh²)/(2nh)` 一阶修正。
3. **J2a AT 列双路**：AT 的 hi 仍在 GM（列主序镜像，DMA 整列往返），lo 常驻 UB（`n*mp` floats）。
   3a 每次更新读 `(ch,cl)`，`twoProd(vh,wh)` + 低位补 `vh*wl+vl*wh`，`dfSub` 得 `(nh,nl)`；hi 写回 GM、
   nl 经 quickTwoSum 归一后写回 lo 缓冲。**跨列不再降级到 f32** —— 这是 VP-507 的死因所在。
4. **J2b 反射器全 DF**：`ss/vtv` 用 `twoProd(vh,vh)+2*vh*vl` 逐项累加到 DF 和；`nrm/nv` 用 `dfSqrt`；
   `alpha` 与其 lo 同号；`v0 = a0 - alpha` 用 `dfSub`；`v_hat = col * invv` 用 `dfDiv(1,0 → nv)` + `dfMul`。
5. **J2c 回代**：`xj = C_jj / R_jj` 用 `dfDiv`（R_jj 带 lo）；`x_i -= R_ij*xj` 用 `twoProd + dfSub`；
   反缩放 `x = (y_hi+y_lo) * (1/s_j)`，`1/s_j` 用 `dfDiv`、乘用 `dfMul`（f32 版本的 0.5ulp 误差 × |x| 已与目标同量级）。
6. **J2d B 列（C 路径）**：与 3a 同构，lo 走独立的 `ubBtLo`（`k*mp` floats）。3c 对角也写 lo。
7. 附带：**1b 列缩放走 `twoProd`**（否则 AT 一进 GM 只有 24 bit，后续全链白做）；`uSol` 只取 df 结果的 hi（最近 f32）。

## 二、关键实现决策（与 planner 方案的偏离）

planner 提议**扩 workspace** 加 lo 区并同步改 host。实测发现 CPU 仿真 harness 的
`wsBytes` 在 `local/cpu_sim/cpu_sim_main.cpp:241` 是**硬编码** `(2n+2k)*mp*batch*4+1024`，
且项目树只读 —— 扩 GM 会让仿真 OOB（或被迫改只读树，违反纪律）。

→ 改为 **lo 全部 UB 常驻**（workspace 布局、host、harness 全零改动）：
- lo 需求 `(n + k + 1) * mp` floats。`P0b` 实测：n=64 → 34KB、n=96 → 75KB、n=128 → 133KB；
  加现有约 15KB 均 < 192KB UB。
- `Init` 里门控 `dfUbFloats*4 + 16KB <= 160KB`；超限（n≳160）自动退化回 f32 路径（`mUseDf=false`，
  此时 lo buffer 只占 8 floats，所有 lo 读写都被 `mUseDf` 守卫）。
- 转置写入的 AT/BT 全部来自 f32 输入 ⇒ lo 精确为 0，每 batch 开头清零即可，**不伪造精度**。

代价：`mUseDf` 的每元素分支 + `GetValue/SetValue` 次数约 2 倍。实测 -O0 CPU 仿真 wall_ms
prev 3520.6 / 7476.4 → v508 3545.9 / 7604.6（+0.7% / +1.7%），DMA 次数与算法结构未变。

## 三、结论与量化（J3/J4/J5）

| shape (k=4,batch=1) | prev margin | v508 margin | nk-1 降幅 | 其它 better/same/worse | 翻转 | 全局 worst prev→v508 |
|---|---|---|---|---|---|---|
| m=128 n=64 | 0.042 (nk-1 0.004255) | 0.001 (nk-1 **0.000034**) | **125.37x** | 217 / 28 / 10 | **0** | 0.0419 → 0.00085 |
| m=192 n=96 | 0.089 (nk-1 0.003584) | 0.001 (nk-1 **0.000238**) | **15.07x** | 351 / 26 / 6 | **0** | 0.0886 → 0.00083 |

- J3：`--build-only` rc=0；两 shape `=> PASS`（bad_sol=0 / bad_res=0）。J2 要求的 n=128 补测：
  `m=256 n=128` `usedf=1 loKB=133` → PASS（`sim_v508_m256n128.log`）。
- J4：`base`（V228 置 0）nk-1 ratio 9815/9833、bad_sol=1；`prev`（去置0）0.004255/0.003584 是基线；
  `v508` 0.000034/0.000238。10 个「变大」元素的 err 全在 1e-6 以下（最大 5.9e-6，ratio 0.00085），
  无一个越过门槛 ⇒ 「不得匹配→不匹配」满足。
- J5 **未触发**：全链在 n=64/96/128 上 UB 与性能均可行，无需裁剪子集。退化门控仅作大 shape 保护，
  另测 `m=256 n=256`（`usedf=0`）确认退化路径不越界、仍 PASS（`sim_v508_m256n256_usedf0.log`）。
- **为什么 192x96 只有 15x**：已到 f32 输出网格下界。|x[nk-1]|≈59 ⇒ 0.5ulp≈3.5e-6，实测 err 1.42e-6；
  继续加深表示不会再有量级收益。128x64 恰好落在 f32 格点附近（err 1.84e-7）→ 125x。

**与 VP-507 的对照（本节点的核心信息）**：同样的底、同样的「删置0」，VP-507 只补单次 `c -= v*w`
的乘积 → nk-1 一降一升（0.0043→0.0014、0.0036→0.0053），107/150 个非 nk-1 元素变大，cond=1e4
上 PASS(0.359)→FAIL(7.158)。本变体把 lo 做成**跨列常驻**、并把反射器与回代也抬到 48 bit 后，
两个 shape 的 nk-1 都稳定下降、其它元素 85%/92% 变小、零翻转 ⇒ 跨列 f32 量化确实是那条链的瓶颈。

## 四、复现

```bash
# J3 编译 + 仿真
bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V508-fullff/code VP-508 --build-only
bash tools/build_variant.sh .../W23-V508-fullff/code VP-508 --m=128 --n=64 --k=4 --batch=1 --cores=1
bash tools/build_variant.sh .../W23-V508-fullff/code VP-508 --m=192 --n=96 --k=4 --batch=1 --cores=1

# J4 三版本 dump（harness 副本在 /tmp，只改副本）
mkdir -p /tmp/vm3-VP-508-dump/h/local && cp -r /home/wzh/go/cannjudge/lstsq/local/cpu_sim /tmp/vm3-VP-508-dump/h/local/
python3 instances/VP-508/evidence/patch_cpu_sim_dump.py
bash instances/VP-508/evidence/run_dump.sh     # base / prev / v508 × 两 shape → /tmp/vm3-VP-508-dump/out/dump
python3 instances/VP-508/evidence/analyze_dump.py
```

## 五、坑（供后续节点）

1. **harness `wsBytes` 硬编码**（`cpu_sim_main.cpp:241`）：任何「扩 GM workspace」的方案在 CPU 仿真里都会 OOB。
   要么 UB 常驻（本节点做法），要么只能改只读树。
2. **`local NAME=$1 KD=$2 OUT=$D/out/$NAME` 一行声明**：bash 里 `$NAME` 展开用的是**旧**（环境）值 ——
   本机 `NAME` 环境变量=hostname，导致产物落到 `out/<hostname>/`。必须分行 `local`。
3. `dfAdd/dfSub/quickTwoSum` 的**同址输出**（`dfAdd(a,b,...,a,b)`）必须内部先算局部量再写出，
   否则 `s = a+b` 会覆盖 `a`，`e = b-(s-a)` 全错。
4. 1b 列缩放若留在 f32，AT 一进 GM 就只有 24 bit —— 全链 two-float 的前置条件。
5. 置0 行在底 L334-338（不是任务书写的 L336-338 单行）；3a 在 L256-275、3b L278-296、回代 L309-334。
