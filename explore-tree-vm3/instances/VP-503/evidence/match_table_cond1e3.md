# VP-503 match table — cond1e3 (492 records)


## golden = G1_svd64

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 1.003e-04 | 1.239e-05 | 5.899e-03 | 0.772 | 0.124 | 43.849 | 13 | 22906/25572 | 27 | 19 |
| k1 | 164 | 4.090e-04 | 3.508e-05 | 4.607e-02 | 2.373 | 0.350 | 192.411 | 47 | 18080/25572 | 7 | 8 |

K1 better at nk-1: 44 / 120 (K0 better) / 0 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=1.041e+01 K1=0.000e+00

## golden = G2_qr64

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 1.003e-04 | 1.239e-05 | 5.899e-03 | 0.772 | 0.124 | 43.849 | 13 | 22906/25572 | 27 | 19 |
| k1 | 164 | 4.090e-04 | 3.508e-05 | 4.607e-02 | 2.373 | 0.350 | 192.411 | 47 | 18080/25572 | 7 | 8 |

K1 better at nk-1: 44 / 120 (K0 better) / 0 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=1.041e+01 K1=0.000e+00

## golden = G3_f32naive

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 4.949e-04 | 3.609e-05 | 5.096e-02 | 2.904 | 0.360 | 207.014 | 47 | 17743/25572 | 5 | 9 |
| k1 | 164 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000 | 0.000 | 0.000 | 0 | 25572/25572 | 0 | 164 |

K1 better at nk-1: 164 / 0 (K0 better) / 0 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=1.041e+01 K1=0.000e+00

# Per-shape nk-1 relative error (median over seeds/batches)

| shape | m | n | k | batch | K0 rel(G1) | K1 rel(G1) | K0 rel(G2) | K1 rel(G2) | K0 rel(G3) | K1 rel(G3) |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_t64 | 64 | 4 | 4 | 4 | 1.217e-05 | 3.595e-05 | 1.217e-05 | 3.595e-05 | 5.088e-05 | 0.000e+00 |
| S2_t512 | 128 | 16 | 2 | 16 | 1.064e-05 | 2.541e-05 | 1.064e-05 | 2.541e-05 | 3.155e-05 | 0.000e+00 |
| S3_t3072 | 512 | 256 | 4 | 3 | 2.158e-05 | 7.830e-05 | 2.158e-05 | 7.830e-05 | 7.588e-05 | 0.000e+00 |
| S4_t45 | 45 | 5 | 3 | 3 | 4.098e-05 | 3.130e-05 | 4.098e-05 | 3.130e-05 | 2.436e-05 | 0.000e+00 |
| S5_t300 | 100 | 10 | 10 | 3 | 9.581e-06 | 1.773e-05 | 9.581e-06 | 1.773e-05 | 3.036e-05 | 0.000e+00 |
| S6_t2400 | 256 | 20 | 10 | 12 | 1.351e-05 | 4.781e-05 | 1.351e-05 | 4.781e-05 | 5.901e-05 | 0.000e+00 |

# Per-shape nk-1 margin (max over seeds/batches)

| shape | K0 mar(G1) | K1 mar(G1) | K0 mar(G2) | K1 mar(G2) | K0 mar(G3) | K1 mar(G3) | K1 better count |
|---|---|---|---|---|---|---|---|
| S1_t64 | 2.19 | 4.11 | 2.19 | 4.11 | 4.29 | 0.00 | 3/16 |
| S2_t512 | 0.96 | 7.31 | 0.96 | 7.31 | 7.90 | 0.00 | 18/64 |
| S3_t3072 | 18.94 | 15.79 | 18.94 | 15.79 | 34.78 | 0.00 | 2/12 |
| S4_t45 | 1.95 | 1.68 | 1.95 | 1.68 | 3.19 | 0.00 | 5/12 |
| S5_t300 | 0.46 | 1.12 | 0.46 | 1.12 | 1.26 | 0.00 | 6/12 |
| S6_t2400 | 43.85 | 192.41 | 43.85 | 192.41 | 207.01 | 0.00 | 10/48 |

# Per-shape total match count vs G1 (f64 SVD) and mismatch spread

| shape | K0 match | K1 match | elems | K0 ds(total-1) | K1 ds(total-1) | K0 mism elems | K1 mism elems |
|---|---|---|---|---|---|---|---|
| S1_t64 | 230 | 190 | 256 | 5 | 1 | 26 | 66 |
| S2_t512 | 1909 | 1616 | 2048 | 18 | 5 | 139 | 432 |
| S3_t3072 | 10593 | 8218 | 12288 | 0 | 0 | 1695 | 4070 |
| S4_t45 | 159 | 149 | 180 | 4 | 1 | 21 | 31 |
| S5_t300 | 1121 | 945 | 1200 | 0 | 0 | 79 | 255 |
| S6_t2400 | 8894 | 6962 | 9600 | 0 | 0 | 706 | 2638 |
