## Table 1. Main results on new data

| Dataset | Method | Overall success | Validity | Coverage | Cost | Features changed | Plausibility | Seconds |
|---|---|---|---|---|---|---|---|---|
| HELOC | BRACE | 0.648 ± 0.010 | 0.992 ± 0.016 | 0.653 | 13.35 | 13.4 | 3.82 | 0.0017 |
| HELOC | Margin only | 0.739 ± 0.088 | 0.821 ± 0.098 | 0.900 | 13.19 | 12.7 | 4.07 | 0.0009 |
| HELOC | Wachter-style | 0.434 ± 0.112 | 0.505 ± 0.130 | 0.860 | 7.69 | 10.3 | 3.47 | 0.0010 |
| HELOC | DiCE-random | 0.294 ± 0.054 | 0.535 ± 0.098 | 0.550 | 5.44 | 3.9 | 3.27 | 0.1726 |
| HELOC | Growing Spheres (constrained) | 0.410 ± 0.094 | 0.537 ± 0.123 | 0.763 | 7.06 | 8.7 | 3.39 | 0.0657 |
| GMSC | BRACE | 0.545 ± 0.007 | 0.992 ± 0.013 | 0.550 | 3.05 | 3.7 | 0.72 | 0.0013 |
| GMSC | Margin only | 0.654 ± 0.061 | 0.930 ± 0.087 | 0.703 | 3.96 | 3.7 | 1.15 | 0.0005 |
| GMSC | Wachter-style | 0.450 ± 0.036 | 0.646 ± 0.052 | 0.697 | 1.97 | 3.2 | 0.97 | 0.0004 |
| GMSC | DiCE-random | 0.477 ± 0.047 | 0.722 ± 0.071 | 0.660 | 1.81 | 1.7 | 0.91 | 0.0970 |
| GMSC | Growing Spheres (constrained) | 0.487 ± 0.046 | 0.696 ± 0.066 | 0.700 | 2.35 | 3.8 | 1.02 | 0.0116 |
| Lending Club | BRACE | 0.990 ± 0.008 | 0.993 ± 0.008 | 0.997 | 5.98 | 6.5 | 2.31 | 0.0013 |
| Lending Club | Margin only | 0.991 ± 0.007 | 0.991 ± 0.007 | 1.000 | 5.99 | 6.1 | 2.13 | 0.0005 |
| Lending Club | Wachter-style | 0.569 ± 0.031 | 0.610 ± 0.033 | 0.933 | 2.02 | 4.5 | 1.75 | 0.0005 |
| Lending Club | DiCE-random | 0.627 ± 0.037 | 0.629 ± 0.038 | 0.997 | 2.11 | 1.6 | 1.93 | 0.1460 |
| Lending Club | Growing Spheres (constrained) | 0.710 ± 0.055 | 0.710 ± 0.055 | 1.000 | 2.55 | 5.5 | 1.74 | 0.0097 |
| Synthetic | BRACE | 0.976 ± 0.009 | 0.976 ± 0.009 | 1.000 | 3.31 | 4.5 | 1.15 | 0.0012 |
| Synthetic | Margin only | 0.967 ± 0.010 | 0.967 ± 0.010 | 1.000 | 3.31 | 4.2 | 1.11 | 0.0004 |
| Synthetic | Wachter-style | 0.647 ± 0.017 | 0.655 ± 0.017 | 0.987 | 1.49 | 3.3 | 1.04 | 0.0004 |
| Synthetic | DiCE-random | 0.753 ± 0.003 | 0.753 ± 0.003 | 1.000 | 1.80 | 1.5 | 1.05 | 0.1166 |
| Synthetic | Growing Spheres (constrained) | 0.680 ± 0.017 | 0.680 ± 0.017 | 1.000 | 2.37 | 5.1 | 0.92 | 0.0052 |

## Table 2. Hypothesis checks

| hypothesis | dataset | comparison | scenario | difference | holds |
|---|---|---|---|---|---|
| H1 | HELOC | brace minus wachter | added_data | +0.214 ± 0.109 | True |
| H1 | HELOC | brace minus dice | added_data | +0.354 ± 0.052 | True |
| H2 | HELOC | brace minus margin_only (budget AUC) | added_data | -0.066 ± 0.011 | False |
| H3 | HELOC | gap on resample minus gap on new data | added_data | -0.071 ± 0.243 | False |
| H1 | GMSC | brace minus wachter | added_data | +0.095 ± 0.033 | True |
| H1 | GMSC | brace minus dice | added_data | +0.069 ± 0.043 | True |
| H2 | GMSC | brace minus margin_only (budget AUC) | added_data | -0.001 ± 0.006 | False |
| H3 | GMSC | gap on resample minus gap on new data | added_data | +0.031 ± 0.068 | False |
| H1 | Lending Club | brace minus wachter | later_years | +0.421 ± 0.024 | True |
| H1 | Lending Club | brace minus dice | later_years | +0.363 ± 0.031 | True |
| H2 | Lending Club | brace minus margin_only (budget AUC) | later_years | -0.002 ± 0.001 | False |
| H3 | Lending Club | gap on resample minus gap on new data | later_years | +0.011 ± 0.064 | False |
| H1 | Synthetic | brace minus wachter | shift_medium | +0.329 ± 0.010 | True |
| H1 | Synthetic | brace minus dice | shift_medium | +0.223 ± 0.009 | True |
| H2 | Synthetic | brace minus margin_only (budget AUC) | shift_medium | +0.006 ± 0.002 | True |
| H3 | Synthetic | gap on resample minus gap on new data | shift_medium | +0.288 ± 0.071 | True |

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
