# J1 · dsteqr.f ISCALE / DLASCL 段逐行抄录（含 LAPACK 行号）

源文件：`/home/wzh/go/cannjudge/eigh/work/lapack-src/dsteqr.f`（LAPACK 3.x DSTEQR）
复现命令：`awk 'NR>=213&&NR<=218||NR>=264&&NR<=284||NR>=513&&NR<=528 {printf "%4d: %s\n", NR, $0}' work/lapack-src/dsteqr.f`

## A. 常量段（LAPACK L211–L218）

```
 211: *     Determine the unit roundoff and over/underflow thresholds.
 213:       EPS = DLAMCH( 'E' )            ! ← 双精度单位舍入 eps = 2^-52 = 2.2204460492503131e-16
 214:       EPS2 = EPS**2                  ! ← 4.9303806576313238e-32
 215:       SAFMIN = DLAMCH( 'S' )         ! ← 2.2250738585072014e-308 (DBL_MIN 正规数)
 216:       SAFMAX = ONE / SAFMIN          ! ← 4.4942328371557898e+307
 217:       SSFMAX = SQRT( SAFMAX ) / THREE! ← 2.2346346549904327e+153（上溢安全上界）
 218:       SSFMIN = SQRT( SAFMIN ) / EPS2 ! ← 3.0254624334760299e-123（下溢安全下界）
```

## B. 正向缩放（LAPACK L264–L284；任务书写作 L267–L290，含 ANORM/ISCALE/DLASCL）

```
 264: *     Scale submatrix in rows and columns L to LEND
 266:       ANORM = DLANST( 'M', LEND-L+1, D( L ), E( L ) )   ! ← 子块 max(|D|,|E|)（DLANST 'M' = max abs）
 267:       ISCALE = 0
 268:       IF( ANORM.EQ.ZERO )
 269:      $   GO TO 10                                        ! ← ANORM==0 ⇒ 整个子块跳过迭代（回到块分裂）
 270:       IF( ANORM.GT.SSFMAX ) THEN
 271:          ISCALE = 1
 272:          CALL DLASCL( 'G', 0, 0, ANORM, SSFMAX, LEND-L+1, 1, D( L ), N, INFO )  ! D(L..LEND) *= SSFMAX/ANORM
 275:          CALL DLASCL( 'G', 0, 0, ANORM, SSFMAX, LEND-L,   1, E( L ), N, INFO )  ! E(L..LEND-1) *= SSFMAX/ANORM
 277:       ELSE IF( ANORM.LT.SSFMIN ) THEN
 278:          ISCALE = 2
 279:          CALL DLASCL( 'G', 0, 0, ANORM, SSFMIN, LEND-L+1, 1, D( L ), N, INFO )  ! D(L..LEND) *= SSFMIN/ANORM
 282:          CALL DLASCL( 'G', 0, 0, ANORM, SSFMIN, LEND-L,   1, E( L ), N, INFO )  ! E(L..LEND-1) *= SSFMIN/ANORM
 284:       END IF
```

## C. 反向回缩放（LAPACK L513–L528，label 140；任务书写作 L516–L527）

```
 513: *     Undo scaling if necessary
 515:   140 CONTINUE
 516:       IF( ISCALE.EQ.1 ) THEN
 517:          CALL DLASCL( 'G', 0, 0, SSFMAX, ANORM, LENDSV-LSV+1, 1, D( LSV ), N, INFO )   ! 撤销：*= ANORM/SSFMAX
 519:          CALL DLASCL( 'G', 0, 0, SSFMAX, ANORM, LENDSV-LSV,   1, E( LSV ), N, INFO )
 522:       ELSE IF( ISCALE.EQ.2 ) THEN
 523:          CALL DLASCL( 'G', 0, 0, SSFMIN, ANORM, LENDSV-LSV+1, 1, D( LSV ), N, INFO )   ! 撤销：*= ANORM/SSFMIN
 525:          CALL DLASCL( 'G', 0, 0, SSFMIN, ANORM, LENDSV-LSV,   1, E( LSV ), N, INFO )
 528:       END IF
```

## D. DLASCL 语义（dlascl.f）

`dlascl.f` L37–L38：`A(I,J) *= CTO/CFROM`，只要最终结果不溢出/下溢就无上/下溢。
kernel 侧 two-float 等价写法：`tf_set(D+k, tf_div(tf_mul(tf_get(D+k), tf_mk(CTO)), tf_mk(CFROM)))`
（tf_mul/tf_div 作用在 TwoFloat hi/lo 对，保持 two-float 精度）。

## E. 触发条件与 kernel 存储域的定量对照（关键）

kernel 的 D/E 以 two-float 存放，**hi 分量是 float**（f32 动态范围）。阈值计算：

| 域 | EPS | SAFMIN | SSFMAX=√SAFMAX/3 | SSFMIN=√SAFMIN/EPS² |
|---|---|---|---|---|
| LAPACK double（原样） | 2^-52=2.22e-16 | 2.225e-308 | 2.2346e+153 | 3.0255e-123 |
| f32（kernel hi 域，EPS=2^-23） | 1.1921e-07 | 1.1754944e-38 (FLT_MIN) | 3.0745e+18 | 7.6294e-06 |

结论先验：
- **按 LAPACK double 常量原样移植**：f32 存储的 ANORM 最大 3.4e38 ≪ SSFMAX(2.23e153)，最小 1.4e-45 ≫ SSFMIN(3.0e-123) ⇒ **ISCALE 永远为 0，整段是 no-op**。
- 若误用 kernel 现有 `EPS_F=2^-53` 去算 SSFMIN，则 SSFMIN=√FLT_MIN/EPS2F ≈ 8.8e12，会把几乎所有矩阵误判为"过小"而缩放 ⇒ 必须用与 hi 存储匹配的 `EPS=2^-23`。
- 只有在 f32 域适配阈值下，ANORM<7.6294e-06（ISCALE=2）或 ANORM>3.0745e+18（ISCALE=1）才会真正执行缩放。
