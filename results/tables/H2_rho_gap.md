**H2: recall gap (B - OvA) per class vs rho_k, LR, synthetic grid (fold-averaged, one point per cell x seed x class)**

|    | class_weight   | comparison    | overlap   |   n_points |   mean_gap |   spearman_r_descriptive |
|---:|:---------------|:--------------|:----------|-----------:|-----------:|-------------------------:|
|  0 | none           | Softmax - OvA | all       |        180 |     0.0105 |                    0.707 |
|  1 | none           | Softmax - OvA | low       |         60 |     0.0068 |                    0.536 |
|  2 | none           | Softmax - OvA | medium    |         60 |     0.0205 |                    0.909 |
|  3 | none           | Softmax - OvA | high      |         60 |     0.0043 |                    0.635 |
|  4 | none           | OvO - OvA     | all       |        180 |     0.0098 |                    0.658 |
|  5 | none           | OvO - OvA     | low       |         60 |     0.004  |                    0.409 |
|  6 | none           | OvO - OvA     | medium    |         60 |     0.0192 |                    0.872 |
|  7 | none           | OvO - OvA     | high      |         60 |     0.0063 |                    0.588 |
|  8 | balanced       | Softmax - OvA | all       |        180 |     0.0042 |                    0.734 |
|  9 | balanced       | Softmax - OvA | low       |         60 |     0.0012 |                    0.666 |
| 10 | balanced       | Softmax - OvA | medium    |         60 |     0.0074 |                    0.768 |
| 11 | balanced       | Softmax - OvA | high      |         60 |     0.0042 |                    0.84  |
| 12 | balanced       | OvO - OvA     | all       |        180 |     0.003  |                    0.688 |
| 13 | balanced       | OvO - OvA     | low       |         60 |    -0.0012 |                    0.401 |
| 14 | balanced       | OvO - OvA     | medium    |         60 |     0.0061 |                    0.835 |
| 15 | balanced       | OvO - OvA     | high      |         60 |     0.0039 |                    0.824 |
