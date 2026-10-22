# VP-503 match table — cond10 (492 records)


## golden = G1_svd64

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 1.037e-06 | 3.640e-07 | 1.516e-05 | 0.004 | 0.003 | 0.031 | 0 | 25572/25572 | 0 | 164 |
| k1 | 164 | 4.688e-06 | 8.151e-07 | 3.692e-04 | 0.009 | 0.006 | 0.063 | 0 | 25572/25572 | 0 | 164 |

K1 better at nk-1: 41 / 114 (K0 better) / 9 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=8.172e-03 K1=0.000e+00

## golden = G2_qr64

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 1.037e-06 | 3.640e-07 | 1.516e-05 | 0.004 | 0.003 | 0.031 | 0 | 25572/25572 | 0 | 164 |
| k1 | 164 | 4.688e-06 | 8.151e-07 | 3.692e-04 | 0.009 | 0.006 | 0.063 | 0 | 25572/25572 | 0 | 164 |

K1 better at nk-1: 41 / 114 (K0 better) / 9 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=8.172e-03 K1=0.000e+00

## golden = G3_f32naive

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 5.078e-06 | 8.047e-07 | 3.842e-04 | 0.010 | 0.006 | 0.081 | 0 | 25572/25572 | 0 | 164 |
| k1 | 164 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000 | 0.000 | 0.000 | 0 | 25572/25572 | 0 | 164 |

K1 better at nk-1: 157 / 0 (K0 better) / 7 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=8.172e-03 K1=0.000e+00

# Per-shape nk-1 relative error (median over seeds/batches)

| shape | m | n | k | batch | K0 rel(G1) | K1 rel(G1) | K0 rel(G2) | K1 rel(G2) | K0 rel(G3) | K1 rel(G3) |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_t64 | 64 | 4 | 4 | 4 | 4.280e-07 | 6.933e-07 | 4.280e-07 | 6.933e-07 | 8.607e-07 | 0.000e+00 |
| S2_t512 | 128 | 16 | 2 | 16 | 4.190e-07 | 7.818e-07 | 4.190e-07 | 7.818e-07 | 6.605e-07 | 0.000e+00 |
| S3_t3072 | 512 | 256 | 4 | 3 | 1.156e-06 | 1.207e-06 | 1.156e-06 | 1.207e-06 | 1.904e-06 | 0.000e+00 |
| S4_t45 | 45 | 5 | 3 | 3 | 2.979e-07 | 4.330e-07 | 2.979e-07 | 4.330e-07 | 3.872e-07 | 0.000e+00 |
| S5_t300 | 100 | 10 | 10 | 3 | 1.658e-07 | 4.695e-07 | 1.658e-07 | 4.695e-07 | 3.689e-07 | 0.000e+00 |
| S6_t2400 | 256 | 20 | 10 | 12 | 3.121e-07 | 1.017e-06 | 3.121e-07 | 1.017e-06 | 1.016e-06 | 0.000e+00 |

# Per-shape nk-1 margin (max over seeds/batches)

| shape | K0 mar(G1) | K1 mar(G1) | K0 mar(G2) | K1 mar(G2) | K0 mar(G3) | K1 mar(G3) | K1 better count |
|---|---|---|---|---|---|---|---|
| S1_t64 | 0.02 | 0.01 | 0.02 | 0.01 | 0.03 | 0.00 | 7/16 |
| S2_t512 | 0.02 | 0.06 | 0.02 | 0.06 | 0.08 | 0.00 | 16/64 |
| S3_t3072 | 0.03 | 0.03 | 0.03 | 0.03 | 0.06 | 0.00 | 5/12 |
| S4_t45 | 0.01 | 0.05 | 0.01 | 0.05 | 0.05 | 0.00 | 3/12 |
| S5_t300 | 0.00 | 0.01 | 0.00 | 0.01 | 0.01 | 0.00 | 3/12 |
| S6_t2400 | 0.01 | 0.05 | 0.01 | 0.05 | 0.05 | 0.00 | 7/48 |

# Per-shape total match count vs G1 (f64 SVD) and mismatch spread

| shape | K0 match | K1 match | elems | K0 ds(total-1) | K1 ds(total-1) | K0 mism elems | K1 mism elems |
|---|---|---|---|---|---|---|---|
| S1_t64 | 256 | 256 | 256 | 0 | 0 | 0 | 0 |
| S2_t512 | 2048 | 2048 | 2048 | 0 | 0 | 0 | 0 |
| S3_t3072 | 12288 | 12288 | 12288 | 0 | 0 | 0 | 0 |
| S4_t45 | 180 | 180 | 180 | 0 | 0 | 0 | 0 |
| S5_t300 | 1200 | 1200 | 1200 | 0 | 0 | 0 | 0 |
| S6_t2400 | 9600 | 9600 | 9600 | 0 | 0 | 0 | 0 |
