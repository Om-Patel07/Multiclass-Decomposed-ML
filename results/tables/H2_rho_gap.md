**H2: recall gap (B - OvA) per class vs rho_k, LR, synthetic grid**

|    | class_weight   | comparison    | overlap   |   n |   mean_gap |   spearman_r |   spearman_p |   slope_per_log10_rho |   slope_p |
|---:|:---------------|:--------------|:----------|----:|-----------:|-------------:|-------------:|----------------------:|----------:|
|  0 | none           | Softmax - OvA | all       | 900 |     0.0105 |        0.483 |     9.23e-54 |                0.0305 | 2.16e-42  |
|  1 | none           | Softmax - OvA | low       | 300 |     0.0068 |        0.338 |     1.81e-09 |                0.0253 | 2.16e-13  |
|  2 | none           | Softmax - OvA | medium    | 300 |     0.0205 |        0.677 |     1.24e-41 |                0.0541 | 6.39e-28  |
|  3 | none           | Softmax - OvA | high      | 300 |     0.0043 |        0.405 |     2.75e-13 |                0.0121 | 6.89e-08  |
|  4 | none           | OvO - OvA     | all       | 900 |     0.0098 |        0.443 |     1.49e-44 |                0.0279 | 1.25e-34  |
|  5 | none           | OvO - OvA     | low       | 300 |     0.004  |        0.214 |     0.000185 |                0.0159 | 1.6e-07   |
|  6 | none           | OvO - OvA     | medium    | 300 |     0.0192 |        0.662 |     3.18e-39 |                0.0546 | 1.18e-25  |
|  7 | none           | OvO - OvA     | high      | 300 |     0.0063 |        0.387 |     3.75e-12 |                0.0132 | 2.1e-07   |
|  8 | balanced       | Softmax - OvA | all       | 900 |     0.0042 |        0.608 |     5.41e-92 |                0.067  | 1.49e-101 |
|  9 | balanced       | Softmax - OvA | low       | 300 |     0.0012 |        0.385 |     4.62e-12 |                0.0208 | 5.99e-12  |
| 10 | balanced       | Softmax - OvA | medium    | 300 |     0.0074 |        0.673 |     5.68e-41 |                0.0769 | 4.07e-39  |
| 11 | balanced       | Softmax - OvA | high      | 300 |     0.0042 |        0.749 |     2.88e-55 |                0.1034 | 7.84e-65  |
| 12 | balanced       | OvO - OvA     | all       | 900 |     0.003  |        0.577 |     6.6e-81  |                0.0635 | 5.97e-96  |
| 13 | balanced       | OvO - OvA     | low       | 300 |    -0.0012 |        0.295 |     1.96e-07 |                0.0124 | 5.99e-05  |
| 14 | balanced       | OvO - OvA     | medium    | 300 |     0.0061 |        0.708 |     6.08e-47 |                0.0764 | 4.55e-47  |
| 15 | balanced       | OvO - OvA     | high      | 300 |     0.0039 |        0.711 |     1.47e-47 |                0.1016 | 1.56e-62  |
