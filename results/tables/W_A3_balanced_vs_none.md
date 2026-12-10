**A3 paired Wilcoxon (balanced - none)**

|    | model           | a        | b    | metric     | unit   |   n_pairs |   median_diff |   statistic |     p_value |
|---:|:----------------|:---------|:-----|:-----------|:-------|----------:|--------------:|------------:|------------:|
|  0 | linear_svm/ova  | balanced | none | macro_f1   | seed   |        60 |   0.0022851   |       500   | 0.00225012  |
|  1 | linear_svm/ova  | balanced | none | min_recall | seed   |        60 |   0.0735288   |       109.5 | 4.81343e-09 |
|  2 | linear_svm/ovo  | balanced | none | macro_f1   | seed   |        60 |  -0.00199227  |       854   | 0.814995    |
|  3 | linear_svm/ovo  | balanced | none | min_recall | seed   |        60 |   0.0398742   |       118   | 1.81068e-08 |
|  4 | lr/ova/sum_norm | balanced | none | macro_f1   | seed   |        60 |   0.00398074  |       427   | 0.00054628  |
|  5 | lr/ova/sum_norm | balanced | none | min_recall | seed   |        60 |   0.071812    |        88   | 1.78976e-09 |
|  6 | lr/ovo/coupling | balanced | none | macro_f1   | seed   |        60 |  -0.000609368 |       892   | 0.865547    |
|  7 | lr/ovo/coupling | balanced | none | min_recall | seed   |        60 |   0.0594792   |       157   | 2.40361e-08 |
|  8 | lr/softmax      | balanced | none | macro_f1   | seed   |        60 |  -0.00214126  |       831   | 0.536328    |
|  9 | lr/softmax      | balanced | none | min_recall | seed   |        60 |   0.0515031   |       188   | 8.70425e-08 |
| 10 | rbf_svm/ovo     | balanced | none | macro_f1   | seed   |        60 |  -0.00127093  |       877   | 0.779676    |
| 11 | rbf_svm/ovo     | balanced | none | min_recall | seed   |        60 |   0.0488594   |       115.5 | 6.31447e-09 |
