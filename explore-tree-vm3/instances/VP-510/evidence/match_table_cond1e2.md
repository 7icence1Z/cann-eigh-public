# VP-510 · K0/K1/K2 vs f32 scipy.lapack.sgels golden (cond=100)

K0 = current kernel order (non-normalized v, beta=2/vtv, TwoSum on ss/vtv/w).  
K1 = plain LAPACK sgeqrf/sormqr order (dlarfg tau form, plain f32 sdot/saxpy).  
K2 = K0 with plain ss/vtv, TwoSum kept on w.  
Tolerance: `1e-4 + 1e-4*|golden|` (harness contract).


### S1_t64  (m=64 n=4 k=4 batch=4, cond=100, 12 batches, 192 elements)

| variant | bad | match | bad rate | nk-1 margin (median / max) | max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |
|---|---|---|---|---|---|---|---|---|
| K0 | 2 | 190/192 | 0.0104 | 0.05 / 1.42 | 9.556e-04 | 1 | 1 | <=3:2 |
| K1 | 3 | 189/192 | 0.0156 | 0.06 / 0.21 | 1.001e-03 | 0 | 0 | <=3:3 |
| K2 | 8 | 184/192 | 0.0417 | 0.06 / 3.53 | 1.938e-03 | 0 | 0 | <=3:7, >3:1 |
| K1b | 3 | 189/192 | 0.0156 | 0.06 / 0.21 | 1.001e-03 | 0 | 0 | <=3:3 |
| K1c | 7 | 185/192 | 0.0365 | 0.07 / 0.37 | 1.751e-03 | 0 | 0 | <=3:7 |

### S2_t512  (m=128 n=16 k=2 batch=16, cond=100, 48 batches, 1536 elements)

| variant | bad | match | bad rate | nk-1 margin (median / max) | max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |
|---|---|---|---|---|---|---|---|---|
| K0 | 8 | 1528/1536 | 0.0052 | 0.03 / 1.23 | 6.046e-04 | 2 | 2 | <=3:7, >3:1 |
| K1 | 16 | 1520/1536 | 0.0104 | 0.05 / 2.68 | 1.190e-03 | 5 | 5 | <=3:16 |
| K2 | 13 | 1523/1536 | 0.0085 | 0.03 / 1.20 | 1.291e-03 | 3 | 4 | <=3:13 |
| K1b | 16 | 1520/1536 | 0.0104 | 0.05 / 2.68 | 1.190e-03 | 5 | 5 | <=3:16 |
| K1c | 17 | 1519/1536 | 0.0111 | 0.03 / 2.46 | 1.656e-03 | 3 | 3 | <=3:16, >3:1 |

### S3_t3072  (m=512 n=256 k=4 batch=3, cond=100, 9 batches, 9216 elements)

| variant | bad | match | bad rate | nk-1 margin (median / max) | max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |
|---|---|---|---|---|---|---|---|---|
| K0 | 112 | 9104/9216 | 0.0122 | 0.02 / 1.46 | 6.180e-04 | 0 | 0 | <=3:110, >3:2 |
| K1 | 344 | 8872/9216 | 0.0373 | 0.06 / 1.67 | 1.287e-03 | 0 | 0 | <=3:308, >3:36 |
| K2 | 204 | 9012/9216 | 0.0221 | 0.04 / 0.57 | 1.296e-03 | 0 | 0 | <=3:182, >3:22 |
| K1b | 352 | 8864/9216 | 0.0382 | 0.06 / 1.67 | 1.281e-03 | 0 | 0 | <=3:313, >3:39 |
| K1c | 300 | 8916/9216 | 0.0326 | 0.06 / 2.69 | 1.305e-03 | 0 | 0 | <=3:269, >3:31 |

### S4_t45  (m=45 n=5 k=3 batch=3, cond=100, 9 batches, 135 elements)

| variant | bad | match | bad rate | nk-1 margin (median / max) | max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |
|---|---|---|---|---|---|---|---|---|
| K0 | 0 | 135/135 | 0.0000 | 0.02 / 0.37 | 5.684e-04 | 0 | 0 | - |
| K1 | 0 | 135/135 | 0.0000 | 0.02 / 0.08 | 5.798e-04 | 0 | 0 | - |
| K2 | 1 | 134/135 | 0.0074 | 0.02 / 0.39 | 4.396e-04 | 0 | 1 | <=3:1 |
| K1b | 0 | 135/135 | 0.0000 | 0.02 / 0.08 | 5.798e-04 | 0 | 0 | - |
| K1c | 1 | 134/135 | 0.0074 | 0.03 / 0.08 | 4.311e-04 | 0 | 1 | <=3:1 |

### S5_t300  (m=100 n=10 k=10 batch=3, cond=100, 9 batches, 900 elements)

| variant | bad | match | bad rate | nk-1 margin (median / max) | max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |
|---|---|---|---|---|---|---|---|---|
| K0 | 3 | 897/900 | 0.0033 | 0.02 / 0.14 | 4.044e-04 | 0 | 0 | <=3:3 |
| K1 | 8 | 892/900 | 0.0089 | 0.02 / 0.16 | 1.213e-03 | 0 | 0 | <=3:7, >3:1 |
| K2 | 12 | 888/900 | 0.0133 | 0.04 / 0.46 | 6.714e-04 | 0 | 0 | <=3:11, >3:1 |
| K1b | 8 | 892/900 | 0.0089 | 0.02 / 0.16 | 1.205e-03 | 0 | 0 | <=3:7, >3:1 |
| K1c | 11 | 889/900 | 0.0122 | 0.02 / 0.10 | 1.117e-03 | 0 | 0 | <=3:10, >3:1 |

### S6_t2400  (m=256 n=20 k=10 batch=12, cond=100, 36 batches, 7200 elements)

| variant | bad | match | bad rate | nk-1 margin (median / max) | max abs diff | only-nk1 batches | all-bads-in-last-row batches | bad margin hist |
|---|---|---|---|---|---|---|---|---|
| K0 | 18 | 7182/7200 | 0.0025 | 0.03 / 0.57 | 5.970e-04 | 0 | 0 | <=3:18 |
| K1 | 122 | 7078/7200 | 0.0169 | 0.07 / 1.87 | 2.419e-03 | 0 | 0 | <=3:109, >3:13 |
| K2 | 67 | 7133/7200 | 0.0093 | 0.04 / 1.64 | 1.556e-03 | 0 | 0 | <=3:65, >3:2 |
| K1b | 121 | 7079/7200 | 0.0168 | 0.07 / 1.87 | 2.457e-03 | 0 | 0 | <=3:108, >3:13 |
| K1c | 129 | 7071/7200 | 0.0179 | 0.09 / 2.47 | 1.516e-03 | 0 | 1 | <=3:109, >3:20 |

## Overall

| variant | bad | match | nk-1 margin (median / max) | max abs diff | only-nk1 batches | bad margin hist |
|---|---|---|---|---|---|---|
| K0 | 143 | 19036/19179 | 0.03 / 1.46 | 9.556e-04 | 3 | <=3:140, >3:3 |
| K1 | 493 | 18686/19179 | 0.05 / 2.68 | 2.419e-03 | 5 | <=3:443, >3:50 |
| K2 | 305 | 18874/19179 | 0.03 / 3.53 | 1.938e-03 | 3 | <=3:279, >3:26 |
| K1b | 500 | 18679/19179 | 0.05 / 2.68 | 2.457e-03 | 5 | <=3:447, >3:53 |
| K1c | 465 | 18714/19179 | 0.05 / 2.69 | 1.751e-03 | 3 | <=3:412, >3:53 |

## J3 inputs

- per-shape winner by bad count: {'K0': 6, 'K1': 0, 'K2': 0, 'K1b': 0, 'K1c': 0}
- shapes where K1 < K0: 0/6
- shapes where K1 bad == 0: 1/6
