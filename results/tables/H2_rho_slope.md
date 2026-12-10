**H2: per-class recall vs log10(rho_k), OLS slope per LR strategy and paired slope differences, 95% CI from a cluster bootstrap over (cell, seed) units**

|    | class_weight   | overlap   | quantity      |   n_points |   n_units |   slope_per_log10_rho | ci95_cluster_bootstrap   |
|---:|:---------------|:----------|:--------------|-----------:|----------:|----------------------:|:-------------------------|
|  0 | none           | low       | OvA           |         60 |        15 |                -0.125 | [-0.147, -0.103]         |
|  1 | none           | low       | OvO           |         60 |        15 |                -0.109 | [-0.126, -0.094]         |
|  2 | none           | low       | Softmax       |         60 |        15 |                -0.099 | [-0.119, -0.084]         |
|  3 | none           | low       | OvA - Softmax |         60 |        15 |                -0.025 | [-0.032, -0.015]         |
|  4 | none           | low       | OvA - OvO     |         60 |        15 |                -0.016 | [-0.025, -0.006]         |
|  5 | none           | medium    | OvA           |         60 |        15 |                -0.444 | [-0.489, -0.420]         |
|  6 | none           | medium    | OvO           |         60 |        15 |                -0.389 | [-0.427, -0.364]         |
|  7 | none           | medium    | Softmax       |         60 |        15 |                -0.39  | [-0.425, -0.365]         |
|  8 | none           | medium    | OvA - Softmax |         60 |        15 |                -0.054 | [-0.073, -0.043]         |
|  9 | none           | medium    | OvA - OvO     |         60 |        15 |                -0.055 | [-0.073, -0.043]         |
| 10 | none           | high      | OvA           |         60 |        15 |                -0.585 | [-0.682, -0.542]         |
| 11 | none           | high      | OvO           |         60 |        15 |                -0.572 | [-0.658, -0.533]         |
| 12 | none           | high      | Softmax       |         60 |        15 |                -0.573 | [-0.660, -0.534]         |
| 13 | none           | high      | OvA - Softmax |         60 |        15 |                -0.012 | [-0.023, -0.007]         |
| 14 | none           | high      | OvA - OvO     |         60 |        15 |                -0.013 | [-0.024, -0.008]         |
| 15 | balanced       | low       | OvA           |         60 |        15 |                -0.036 | [-0.049, -0.021]         |
| 16 | balanced       | low       | OvO           |         60 |        15 |                -0.023 | [-0.031, -0.012]         |
| 17 | balanced       | low       | Softmax       |         60 |        15 |                -0.015 | [-0.027, -0.003]         |
| 18 | balanced       | low       | OvA - Softmax |         60 |        15 |                -0.021 | [-0.028, -0.014]         |
| 19 | balanced       | low       | OvA - OvO     |         60 |        15 |                -0.012 | [-0.022, -0.005]         |
| 20 | balanced       | medium    | OvA           |         60 |        15 |                -0.093 | [-0.111, -0.076]         |
| 21 | balanced       | medium    | OvO           |         60 |        15 |                -0.016 | [-0.040, 0.009]          |
| 22 | balanced       | medium    | Softmax       |         60 |        15 |                -0.016 | [-0.028, -0.001]         |
| 23 | balanced       | medium    | OvA - Softmax |         60 |        15 |                -0.077 | [-0.088, -0.070]         |
| 24 | balanced       | medium    | OvA - OvO     |         60 |        15 |                -0.076 | [-0.091, -0.067]         |
| 25 | balanced       | high      | OvA           |         60 |        15 |                -0.103 | [-0.129, -0.082]         |
| 26 | balanced       | high      | OvO           |         60 |        15 |                -0.002 | [-0.024, 0.016]          |
| 27 | balanced       | high      | Softmax       |         60 |        15 |                -0     | [-0.019, 0.016]          |
| 28 | balanced       | high      | OvA - Softmax |         60 |        15 |                -0.103 | [-0.114, -0.096]         |
| 29 | balanced       | high      | OvA - OvO     |         60 |        15 |                -0.102 | [-0.117, -0.088]         |
