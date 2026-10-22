# VP-503 ablation vs G1 (f64 SVD) — cond10, 164 datasets

| variant | nk1 rel mean | nk1 rel med | nk1 rel max | nk1 margin mean | nk1 margin max | nk1 fail (m>1) | mismatch elems / total |
|---|---|---|---|---|---|---|---|
| K0_comp_vhat | 1.037e-06 | 3.640e-07 | 1.516e-05 | 0.004 | 0.031 | 0 | 0 / 25572 |
| V1_plain_vhat | 4.784e-06 | 9.348e-07 | 3.129e-04 | 0.011 | 0.099 | 0 | 0 / 25572 |
| V2_comp_tau | 1.387e-06 | 2.836e-07 | 5.244e-05 | 0.004 | 0.025 | 0 | 0 / 25572 |
| K1_plain_tau | 4.688e-06 | 8.151e-07 | 3.692e-04 | 0.009 | 0.063 | 0 | 0 / 25572 |

## per shape

| shape | variant | nk1 rel med | nk1 margin max | nk1 fail | mismatch elems |
|---|---|---|---|---|---|
| S1_t64 | K0_comp_vhat | 4.280e-07 | 0.017 | 0 | 0/256 |
| S1_t64 | V1_plain_vhat | 3.004e-07 | 0.038 | 0 | 0/256 |
| S1_t64 | V2_comp_tau | 1.344e-07 | 0.013 | 0 | 0/256 |
| S1_t64 | K1_plain_tau | 6.933e-07 | 0.013 | 0 | 0/256 |
| S2_t512 | K0_comp_vhat | 4.190e-07 | 0.022 | 0 | 0/2048 |
| S2_t512 | V1_plain_vhat | 8.093e-07 | 0.030 | 0 | 0/2048 |
| S2_t512 | V2_comp_tau | 3.188e-07 | 0.017 | 0 | 0/2048 |
| S2_t512 | K1_plain_tau | 7.818e-07 | 0.063 | 0 | 0/2048 |
| S3_t3072 | K0_comp_vhat | 1.156e-06 | 0.031 | 0 | 0/12288 |
| S3_t3072 | V1_plain_vhat | 1.960e-06 | 0.082 | 0 | 0/12288 |
| S3_t3072 | V2_comp_tau | 1.185e-06 | 0.019 | 0 | 0/12288 |
| S3_t3072 | K1_plain_tau | 1.207e-06 | 0.031 | 0 | 0/12288 |
| S4_t45 | K0_comp_vhat | 2.979e-07 | 0.009 | 0 | 0/180 |
| S4_t45 | V1_plain_vhat | 6.501e-07 | 0.049 | 0 | 0/180 |
| S4_t45 | V2_comp_tau | 3.234e-07 | 0.025 | 0 | 0/180 |
| S4_t45 | K1_plain_tau | 4.330e-07 | 0.047 | 0 | 0/180 |
| S5_t300 | K0_comp_vhat | 1.658e-07 | 0.003 | 0 | 0/1200 |
| S5_t300 | V1_plain_vhat | 1.194e-06 | 0.027 | 0 | 0/1200 |
| S5_t300 | V2_comp_tau | 2.611e-07 | 0.022 | 0 | 0/1200 |
| S5_t300 | K1_plain_tau | 4.695e-07 | 0.011 | 0 | 0/1200 |
| S6_t2400 | K0_comp_vhat | 3.121e-07 | 0.012 | 0 | 0/9600 |
| S6_t2400 | V1_plain_vhat | 1.655e-06 | 0.099 | 0 | 0/9600 |
| S6_t2400 | V2_comp_tau | 2.722e-07 | 0.015 | 0 | 0/9600 |
| S6_t2400 | K1_plain_tau | 1.017e-06 | 0.045 | 0 | 0/9600 |
