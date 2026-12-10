**Main grid, LR strategies, paired Wilcoxon (a - b)**

|    | a   | b       | metric   | unit   |   n_pairs |   median_diff |   statistic |     p_value |
|---:|:----|:--------|:---------|:-------|----------:|--------------:|------------:|------------:|
|  0 | ova | softmax | macro_f1 | seed   |        45 |   -0.00559825 |          88 | 9.62196e-08 |
|  1 | ovo | softmax | macro_f1 | seed   |        45 |   -6.7519e-06 |         508 | 0.919882    |
|  2 | ova | ovo     | macro_f1 | seed   |        45 |   -0.00476873 |         118 | 1.1685e-06  |
|  3 | ova | softmax | ece      | seed   |        45 |    0.00409711 |         297 | 0.0120248   |
|  4 | ovo | softmax | ece      | seed   |        45 |    0.0031774  |         257 | 0.00273654  |
|  5 | ova | ovo     | ece      | seed   |        45 |    0.00166968 |         511 | 0.946539    |
|  6 | ova | softmax | log_loss | seed   |        45 |    0.00636676 |         238 | 0.00123065  |
|  7 | ovo | softmax | log_loss | seed   |        45 |    0.0025145  |         134 | 3.76997e-06 |
|  8 | ova | ovo     | log_loss | seed   |        45 |    0.00145059 |         428 | 0.318336    |
