## Table 1. Main results on new data

| Dataset | Method | Overall success | Validity | Coverage | Cost | Features changed | Plausibility | Seconds |
|---|---|---|---|---|---|---|---|---|
| HELOC | BRACE | 0.645 ± 0.020 | 0.987 ± 0.030 | 0.653 | 12.91 | 12.9 | 3.81 | 0.0031 |
| HELOC | Margin only | 0.756 ± 0.091 | 0.846 ± 0.102 | 0.893 | 13.04 | 12.3 | 4.07 | 0.0024 |
| HELOC | Wachter-style | 0.465 ± 0.144 | 0.531 ± 0.164 | 0.877 | 8.19 | 10.5 | 3.48 | 0.0020 |
| HELOC | DiCE-random | 0.307 ± 0.046 | 0.579 ± 0.086 | 0.530 | 4.76 | 3.4 | 3.16 | 4.0937 |
| HELOC | Growing Spheres (constrained) | 0.476 ± 0.141 | 0.560 ± 0.165 | 0.850 | 7.53 | 9.4 | 3.38 | 0.1214 |
| GMSC | BRACE | 0.546 ± 0.002 | 0.999 ± 0.003 | 0.547 | 3.14 | 3.6 | 0.80 | 0.0025 |
| GMSC | Margin only | 0.649 ± 0.015 | 0.910 ± 0.021 | 0.713 | 3.50 | 3.2 | 0.99 | 0.0009 |
| GMSC | Wachter-style | 0.399 ± 0.041 | 0.564 ± 0.058 | 0.707 | 1.51 | 2.2 | 0.83 | 0.0008 |
| GMSC | DiCE-random | 0.469 ± 0.043 | 0.689 ± 0.064 | 0.680 | 1.95 | 1.7 | 0.93 | 9.8646 |
| GMSC | Growing Spheres (constrained) | 0.439 ± 0.067 | 0.619 ± 0.094 | 0.710 | 2.21 | 3.7 | 1.00 | 2.7941 |
| Lending Club | BRACE | 0.971 ± 0.061 | 0.971 ± 0.061 | 1.000 | 5.70 | 6.2 | 2.42 | 0.0083 |
| Lending Club | Margin only | 0.960 ± 0.050 | 0.963 ± 0.050 | 0.997 | 5.44 | 5.9 | 2.33 | 0.0031 |
| Lending Club | Wachter-style | 0.536 ± 0.019 | 0.560 ± 0.020 | 0.957 | 1.92 | 4.3 | 1.84 | 0.0032 |
| Lending Club | DiCE-random | 0.509 ± 0.026 | 0.509 ± 0.026 | 1.000 | 2.06 | 1.4 | 1.96 | 0.2670 |
| Lending Club | Growing Spheres (constrained) | 0.652 ± 0.040 | 0.654 ± 0.040 | 0.997 | 2.57 | 5.8 | 1.76 | 0.0139 |
| Synthetic | BRACE | 0.981 ± 0.016 | 0.985 ± 0.016 | 0.997 | 3.25 | 4.5 | 1.08 | 0.0034 |
| Synthetic | Margin only | 0.977 ± 0.013 | 0.981 ± 0.013 | 0.997 | 3.31 | 4.3 | 1.08 | 0.3853 |
| Synthetic | Wachter-style | 0.639 ± 0.025 | 0.641 ± 0.025 | 0.997 | 1.45 | 3.4 | 1.01 | 0.0007 |
| Synthetic | DiCE-random | 0.739 ± 0.029 | 0.739 ± 0.029 | 1.000 | 1.66 | 1.4 | 1.05 | 1.7971 |
| Synthetic | Growing Spheres (constrained) | 0.647 ± 0.038 | 0.647 ± 0.038 | 1.000 | 2.20 | 5.1 | 0.90 | 0.0065 |

## Table 2. Hypothesis checks

| hypothesis | dataset | comparison | scenario | difference | holds |
|---|---|---|---|---|---|
| H1 | HELOC | brace minus wachter | added_data | +0.179 [+0.083, +0.280] | True |
| H1 | HELOC | brace minus dice | added_data | +0.338 [+0.281, +0.391] | True |
| H2 | HELOC | brace minus margin_only (budget area) | added_data | -0.063 [-0.077, -0.047] | False |
| H3 | HELOC | gap on resample minus gap on new data | added_data | -0.072 [-0.226, +0.069] | False |
| H1 | GMSC | brace minus wachter | added_data | +0.147 [+0.098, +0.199] | True |
| H1 | GMSC | brace minus dice | added_data | +0.077 [+0.036, +0.125] | True |
| H2 | GMSC | brace minus margin_only (budget area) | added_data | -0.052 [-0.064, -0.040] | False |
| H3 | GMSC | gap on resample minus gap on new data | added_data | +0.043 [+0.001, +0.089] | True |
| H1 | Lending Club | brace minus wachter | later_years | +0.435 [+0.373, +0.497] | True |
| H1 | Lending Club | brace minus dice | later_years | +0.462 [+0.401, +0.519] | True |
| H2 | Lending Club | brace minus margin_only (budget area) | later_years | -0.027 [-0.035, -0.018] | False |
| H3 | Lending Club | gap on resample minus gap on new data | later_years | +0.007 [-0.054, +0.065] | False |
| H1 | Synthetic | brace minus wachter | shift_medium | +0.343 [+0.289, +0.397] | True |
| H1 | Synthetic | brace minus dice | shift_medium | +0.243 [+0.197, +0.291] | True |
| H2 | Synthetic | brace minus margin_only (budget area) | shift_medium | +0.018 [+0.003, +0.032] | True |
| H3 | Synthetic | gap on resample minus gap on new data | shift_medium | +0.154 [+0.088, +0.227] | True |

## Table 3. Feasibility rules (number of features)

| dataset | both | down | fixed | months | up | years |
|---|---|---|---|---|---|---|
| GMSC | 5 | 0 | 5 | 0 | 0 | 0 |
| HELOC | 8 | 2 | 6 | 5 | 2 | 0 |
| Lending Club | 6 | 1 | 8 | 0 | 1 | 2 |
| Synthetic | 5 | 1 | 2 | 0 | 0 | 1 |

## Table 4. Deployed model on the test set

| Dataset | accuracy | precision | recall | f1 | roc_auc | approval_rate | rejected |
|---|---|---|---|---|---|---|---|
| HELOC | 0.724 | 0.725 | 0.684 | 0.704 | 0.798 | 0.453 | 1080 |
| GMSC | 0.774 | 0.981 | 0.772 | 0.864 | 0.862 | 0.733 | 6268 |
| Lending Club | 0.618 | 0.893 | 0.619 | 0.731 | 0.657 | 0.583 | 4078 |
| Synthetic | 0.707 | 0.92 | 0.705 | 0.798 | 0.782 | 0.63 | 3698 |

## Table 5. Budget filtered success area, paired differences

| dataset | comparison | difference | result |
|---|---|---|---|
| HELOC | brace minus margin_only | -0.063 [-0.077, -0.047] | margin_only better |
| HELOC | brace minus wachter | -0.068 [-0.118, -0.016] | wachter better |
| HELOC | brace minus dice | -0.014 [-0.047, +0.019] | no clear difference |
| HELOC | brace minus growing_spheres | -0.090 [-0.141, -0.037] | growing_spheres better |
| HELOC | brace minus ensemble_only | -0.069 [-0.089, -0.049] | ensemble_only better |
| HELOC | ensemble_only minus wachter | +0.001 [-0.048, +0.048] | no clear difference |
| HELOC | ensemble_only minus margin_only | +0.006 [-0.013, +0.027] | no clear difference |
| GMSC | brace minus margin_only | -0.052 [-0.064, -0.040] | margin_only better |
| GMSC | brace minus wachter | -0.041 [-0.072, -0.009] | wachter better |
| GMSC | brace minus dice | -0.067 [-0.098, -0.030] | dice better |
| GMSC | brace minus growing_spheres | -0.027 [-0.061, +0.009] | no clear difference |
| GMSC | brace minus ensemble_only | -0.074 [-0.093, -0.053] | ensemble_only better |
| GMSC | ensemble_only minus wachter | +0.033 [+0.002, +0.065] | ensemble_only better |
| GMSC | ensemble_only minus margin_only | +0.022 [+0.002, +0.041] | ensemble_only better |
| Lending Club | brace minus margin_only | -0.027 [-0.035, -0.018] | margin_only better |
| Lending Club | brace minus wachter | -0.107 [-0.143, -0.070] | wachter better |
| Lending Club | brace minus dice | -0.085 [-0.119, -0.051] | dice better |
| Lending Club | brace minus growing_spheres | -0.143 [-0.175, -0.109] | growing_spheres better |
| Lending Club | brace minus ensemble_only | -0.194 [-0.223, -0.163] | ensemble_only better |
| Lending Club | ensemble_only minus wachter | +0.087 [+0.048, +0.129] | ensemble_only better |
| Lending Club | ensemble_only minus margin_only | +0.168 [+0.136, +0.198] | ensemble_only better |
| Synthetic | brace minus margin_only | +0.018 [+0.003, +0.032] | brace better |
| Synthetic | brace minus wachter | -0.079 [-0.123, -0.035] | wachter better |
| Synthetic | brace minus dice | -0.126 [-0.164, -0.088] | dice better |
| Synthetic | brace minus growing_spheres | +0.020 [-0.017, +0.055] | no clear difference |
| Synthetic | brace minus ensemble_only | -0.101 [-0.135, -0.068] | ensemble_only better |
| Synthetic | ensemble_only minus wachter | +0.022 [-0.007, +0.052] | no clear difference |
| Synthetic | ensemble_only minus margin_only | +0.119 [+0.087, +0.153] | ensemble_only better |
