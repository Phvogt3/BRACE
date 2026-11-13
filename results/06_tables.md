## Table 1. Main results on new data

| Dataset | Method | Overall success | Validity | Coverage | Cost | Features changed | Plausibility | Seconds |
|---|---|---|---|---|---|---|---|---|
| HELOC | BRACE | 0.897 ± 0.005 | 0.997 ± 0.005 | 0.900 | 9.71 | 10.6 | 3.63 | 0.0012 |
| HELOC | Wachter | 0.398 ± 0.152 | 0.429 ± 0.164 | 0.927 | 4.07 | 7.1 | 3.26 | 0.0025 |
| HELOC | DiCE | 0.513 ± 0.150 | 0.578 ± 0.170 | 0.887 | 5.15 | 4.1 | 3.45 | 0.1499 |
| HELOC | Growing Spheres | 0.450 ± 0.160 | 0.495 ± 0.176 | 0.910 | 5.08 | 7.8 | 3.21 | 0.0152 |
| GMSC | BRACE | 0.542 ± 0.004 | 0.998 ± 0.007 | 0.543 | 3.66 | 3.9 | 0.79 | 0.0010 |
| GMSC | Wachter | 0.413 ± 0.033 | 0.595 ± 0.048 | 0.693 | 1.36 | 2.1 | 0.85 | 0.0003 |
| GMSC | DiCE | 0.481 ± 0.045 | 0.725 ± 0.068 | 0.663 | 1.82 | 1.7 | 0.92 | 0.0970 |
| GMSC | Growing Spheres | 0.418 ± 0.061 | 0.573 ± 0.084 | 0.730 | 1.89 | 3.9 | 0.96 | 0.0050 |
| Lending Club | BRACE | 0.999 ± 0.004 | 0.999 ± 0.004 | 1.000 | 7.98 | 7.0 | 2.33 | 0.0013 |
| Lending Club | Wachter | 0.521 ± 0.050 | 0.528 ± 0.050 | 0.987 | 1.54 | 3.9 | 1.81 | 0.0004 |
| Lending Club | DiCE | 0.618 ± 0.046 | 0.620 ± 0.046 | 0.997 | 2.06 | 1.6 | 1.91 | 0.1337 |
| Lending Club | Growing Spheres | 0.623 ± 0.037 | 0.625 ± 0.037 | 0.997 | 2.12 | 5.5 | 1.75 | 0.0045 |
| Synthetic | BRACE | 0.994 ± 0.003 | 0.994 ± 0.003 | 1.000 | 4.36 | 5.0 | 1.00 | 0.0013 |
| Synthetic | Wachter | 0.657 ± 0.015 | 0.657 ± 0.015 | 1.000 | 1.46 | 3.1 | 1.02 | 0.0003 |
| Synthetic | DiCE | 0.753 ± 0.003 | 0.753 ± 0.003 | 1.000 | 1.80 | 1.5 | 1.05 | 0.1122 |
| Synthetic | Growing Spheres | 0.644 ± 0.018 | 0.644 ± 0.018 | 1.000 | 1.81 | 5.1 | 0.99 | 0.0030 |

## Table 2. Hypothesis checks

| hypothesis | dataset | comparison | scenario | difference | holds |
|---|---|---|---|---|---|
| H1 | HELOC | brace minus wachter | added_data | +0.499 ± 0.151 | True |
| H1 | HELOC | brace minus dice | added_data | +0.385 ± 0.148 | True |
| H2 | HELOC | brace_m0.5 minus margin_only (validity) | added_data | +0.172 ± 0.068 | True |
| H3 | HELOC | gap on resample minus gap on new data | added_data | -0.080 ± 0.205 | False |
| H1 | GMSC | brace minus wachter | added_data | +0.129 ± 0.032 | True |
| H1 | GMSC | brace minus dice | added_data | +0.061 ± 0.042 | True |
| H2 | GMSC | brace_m0.5 minus margin_only (validity) | added_data | +0.062 ± 0.072 | False |
| H3 | GMSC | gap on resample minus gap on new data | added_data | +0.011 ± 0.075 | False |
| H1 | Lending Club | brace minus wachter | later_years | +0.478 ± 0.051 | True |
| H1 | Lending Club | brace minus dice | later_years | +0.381 ± 0.047 | True |
| H2 | Lending Club | brace_m0.5 minus margin_only (validity) | later_years | +0.014 ± 0.018 | False |
| H3 | Lending Club | gap on resample minus gap on new data | later_years | +0.070 ± 0.135 | False |
| H1 | Synthetic | brace minus wachter | shift_medium | +0.337 ± 0.013 | True |
| H1 | Synthetic | brace minus dice | shift_medium | +0.241 ± 0.004 | True |
| H2 | Synthetic | brace_m0.5 minus margin_only (validity) | shift_medium | -0.019 ± 0.009 | False |
| H3 | Synthetic | gap on resample minus gap on new data | shift_medium | +0.323 ± 0.073 | True |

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
| HELOC | 0.723 | 0.724 | 0.682 | 0.703 | 0.797 | 0.452 | 1082 |
| GMSC | 0.777 | 0.978 | 0.778 | 0.867 | 0.853 | 0.74 | 6082 |
| Lending Club | 0.614 | 0.893 | 0.614 | 0.728 | 0.655 | 0.578 | 4224 |
| Synthetic | 0.7 | 0.916 | 0.701 | 0.794 | 0.773 | 0.631 | 3690 |
