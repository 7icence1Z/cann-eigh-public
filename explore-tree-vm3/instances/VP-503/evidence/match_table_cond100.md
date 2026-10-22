# VP-503 match table — cond100 (492 records)


## golden = G1_svd64

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 5.369e-06 | 1.397e-06 | 2.006e-04 | 0.040 | 0.014 | 0.877 | 0 | 25471/25572 | 11 | 141 |
| k1 | 164 | 1.349e-05 | 5.576e-06 | 1.311e-04 | 0.113 | 0.053 | 0.693 | 0 | 24994/25572 | 24 | 76 |

K1 better at nk-1: 21 / 141 (K0 better) / 2 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=5.692e-01 K1=0.000e+00

## golden = G2_qr64

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 5.369e-06 | 1.397e-06 | 2.006e-04 | 0.040 | 0.014 | 0.877 | 0 | 25471/25572 | 11 | 141 |
| k1 | 164 | 1.349e-05 | 5.576e-06 | 1.311e-04 | 0.113 | 0.053 | 0.693 | 0 | 24994/25572 | 24 | 76 |

K1 better at nk-1: 21 / 141 (K0 better) / 2 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=5.692e-01 K1=0.000e+00

## golden = G3_f32naive

| ver | n_ds | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin med | nk1 margin max | nk1 fail(m>1) | match / elems | ds(total-1) | ds(all match) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k0 | 164 | 1.381e-05 | 5.335e-06 | 1.524e-04 | 0.115 | 0.050 | 0.695 | 0 | 24909/25572 | 26 | 74 |
| k1 | 164 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000 | 0.000 | 0.000 | 0 | 25572/25572 | 0 | 164 |

K1 better at nk-1: 163 / 0 (K0 better) / 1 tie, out of 164 datasets.
max_rel vs G3 over all elems: K0=5.692e-01 K1=0.000e+00

# Per-shape nk-1 relative error (median over seeds/batches)

| shape | m | n | k | batch | K0 rel(G1) | K1 rel(G1) | K0 rel(G2) | K1 rel(G2) | K0 rel(G3) | K1 rel(G3) |
|---|---|---|---|---|---|---|---|---|---|---|
| S1_t64 | 64 | 4 | 4 | 4 | 9.230e-07 | 2.547e-06 | 9.230e-07 | 2.547e-06 | 3.335e-06 | 0.000e+00 |
| S2_t512 | 128 | 16 | 2 | 16 | 1.284e-06 | 3.861e-06 | 1.284e-06 | 3.861e-06 | 4.601e-06 | 0.000e+00 |
| S3_t3072 | 512 | 256 | 4 | 3 | 4.735e-06 | 8.018e-06 | 4.735e-06 | 8.018e-06 | 5.220e-06 | 0.000e+00 |
| S4_t45 | 45 | 5 | 3 | 3 | 2.105e-06 | 6.606e-06 | 2.105e-06 | 6.606e-06 | 6.507e-06 | 0.000e+00 |
| S5_t300 | 100 | 10 | 10 | 3 | 1.231e-06 | 4.586e-06 | 1.231e-06 | 4.586e-06 | 3.569e-06 | 0.000e+00 |
| S6_t2400 | 256 | 20 | 10 | 12 | 1.814e-06 | 1.087e-05 | 1.814e-06 | 1.087e-05 | 1.164e-05 | 0.000e+00 |

# Per-shape nk-1 margin (max over seeds/batches)

| shape | K0 mar(G1) | K1 mar(G1) | K0 mar(G2) | K1 mar(G2) | K0 mar(G3) | K1 mar(G3) | K1 better count |
|---|---|---|---|---|---|---|---|
| S1_t64 | 0.05 | 0.57 | 0.05 | 0.57 | 0.62 | 0.00 | 2/16 |
| S2_t512 | 0.21 | 0.69 | 0.21 | 0.69 | 0.69 | 0.00 | 9/64 |
| S3_t3072 | 0.25 | 0.42 | 0.25 | 0.42 | 0.49 | 0.00 | 3/12 |
| S4_t45 | 0.20 | 0.15 | 0.20 | 0.15 | 0.30 | 0.00 | 3/12 |
| S5_t300 | 0.10 | 0.10 | 0.10 | 0.10 | 0.20 | 0.00 | 0/12 |
| S6_t2400 | 0.88 | 0.68 | 0.88 | 0.68 | 0.67 | 0.00 | 4/48 |

# Per-shape total match count vs G1 (f64 SVD) and mismatch spread

| shape | K0 match | K1 match | elems | K0 ds(total-1) | K1 ds(total-1) | K0 mism elems | K1 mism elems |
|---|---|---|---|---|---|---|---|
| S1_t64 | 255 | 252 | 256 | 1 | 2 | 1 | 4 |
| S2_t512 | 2047 | 2025 | 2048 | 1 | 15 | 1 | 23 |
| S3_t3072 | 12198 | 11953 | 12288 | 0 | 0 | 90 | 335 |
| S4_t45 | 180 | 178 | 180 | 0 | 0 | 0 | 2 |
| S5_t300 | 1197 | 1184 | 1200 | 3 | 2 | 3 | 16 |
| S6_t2400 | 9594 | 9402 | 9600 | 6 | 5 | 6 | 198 |
