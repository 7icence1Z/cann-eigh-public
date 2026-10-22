# verimode3 实例任务书 · VP-510

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是判定「平台 golden = f32 LAPACK sgels」并产出对应 kernel 补丁。

## 一、验证点
- **ID**：VP-510 · 节点 `g10-sgels-f32`
- **新证据（主控真机实测）**：two-float 全链 + 置 0 后，**所有 case 的非 nk-1 元素都变差**（c0 60/64 vs V228 63/64；c2 2304 vs 3042）⇒ 平台 golden 是**纯 f32** 结果，不是 f64。VP-501/VP-503 用 f64 golden 作参照，方向判断可能反了。
- **假设**：平台 golden = LAPACK `sgels`（f32：sgeqrf + sormqr + strtrs，无补偿、朴素顺序）。若成立，则「朴素 f32 LAPACK 顺序」应比当前 kernel（TwoSum 补偿）更接近平台，且 nk-1 误差更小。

## 二、判据
```
J1 用 scipy.linalg.lapack.sgels（f32, trans=0）在 6 组 shape × 3 seed 上生成 golden（cond<=1e3），
   确认 scipy.sgels 在 f32 输入下确实走单精度（返回的 x dtype=float32，或与 sgeqrf 手工链一致）。
J2 实现/复用三条 f32 链：
   K0 = 当前 kernel 顺序（Householder 非单位化 v + TwoSum 补偿 + 回代；VP-503/VP-502 已有代码可直接复用）；
   K1 = 朴素 LAPACK sgels 顺序（普通 f32 累加、saxpy 逐列、不补偿）；
   K2 = 只对 ss/vtv 去补偿、其余保守（中间档）。
   与 sgels golden 比：超容差元素数、nk-1 的 err/lim、以及"是否只有 nk-1 超差"。
J3 关键判定：若 K1 在多数 shape 上 bad=0 或只有 nk-1 一个 bad，且优于 K0 → 假设成立；
   若 K0 仍优于 K1 → 假设否证（说明平台不是 sgels，或 sgels 的 f32 细节不同）。
J4 若假设成立，产出对 kernel 的最小移植补丁（把 tsum_add 从 ss/vtv/w 累加中移除，改普通 f32 顺序；
   标注行号与替换代码；保持 AscendC 语法）。
J5 本地编译验证补丁至少一份（build_variant --build-only rc=0），并仿真一个 shape。
J1-J5 → PASS。node_id=g10-sgels-f32。
```

## 三、执行入口
```
Python: /home/wzh/go/venv-w23/bin/python（numpy/scipy 已装）
参考：/home/wzh/go/verimode3/instances/VP-503/evidence/lapack_order.cpp（K0/K1 已有实现）
     /home/wzh/go/verimode3/instances/VP-502/evidence/sim_qr.cpp（K0 复刻）
     /home/wzh/go/cannjudge/lstsq/local/numpy_ref.py（shape 表）
新目录：work/W23-V510-sgels/code（从 submit/code 或 W20-V228 复制）
编译：bash /home/wzh/go/verimode3/tools/build_variant.sh <dir>/code VP-510 --build-only
```

## 四、纪律
1. 不提交平台；不调用 submit/shared_*。
2. 只写实例目录、/tmp/vm3-VP-510-*、work/W23-V510-sgels/。
3. 每完成一条判据先落 result.json。
4. 预算 45 分钟。

## 五、产物
instances/VP-510/result.json + evidence/（对比表、补丁、build.log）+ notes.md。

## 六、关键提醒
- **不要**再用 f64 golden 下结论（VP-501/503 的教训）。
- 平台真机事实：V228（f32 列均衡 + 置 nk-1=0）是当前最优——8 个 case 只剩 nk-1 一个元素不匹配；c2 3042/3072；c11 2399/2400。
- 已否证：two-float 全链（真机变差）、单点 A 列补偿、C 补偿、MGS2、pivoting、除法 two-float、clamp、迭代精化、重正交、写回路径。
