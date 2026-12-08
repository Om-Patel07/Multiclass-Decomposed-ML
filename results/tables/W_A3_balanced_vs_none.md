**A3 paired Wilcoxon (balanced - none)**

|    | model           | a        | b    | metric     |   n_pairs |   median_diff |   statistic |     p_value |
|---:|:----------------|:---------|:-----|:-----------|----------:|--------------:|------------:|------------:|
|  0 | linear_svm/ova  | balanced | none | macro_f1   |       280 |    0.00752893 |      7828   | 4.40245e-15 |
|  1 | linear_svm/ova  | balanced | none | min_recall |       280 |    0.0983871  |      1134   | 2.58845e-33 |
|  2 | linear_svm/ovo  | balanced | none | macro_f1   |       280 |    0          |     13719   | 0.0213775   |
|  3 | linear_svm/ovo  | balanced | none | min_recall |       280 |    0.0563492  |      1677.5 | 2.3501e-28  |
|  4 | lr/ova/sum_norm | balanced | none | macro_f1   |       280 |    0.00495835 |      9313.5 | 2.89782e-10 |
|  5 | lr/ova/sum_norm | balanced | none | min_recall |       280 |    0.0820513  |       882.5 | 8.09954e-35 |
|  6 | lr/ovo/coupling | balanced | none | macro_f1   |       280 |    0          |     17562   | 0.877552    |
|  7 | lr/ovo/coupling | balanced | none | min_recall |       280 |    0.0769231  |      1469.5 | 9.464e-33   |
|  8 | lr/softmax      | balanced | none | macro_f1   |       280 |    0          |     16874   | 0.774024    |
|  9 | lr/softmax      | balanced | none | min_recall |       280 |    0.0802941  |      1855   | 7.39228e-32 |
| 10 | rbf_svm/ovo     | balanced | none | macro_f1   |       280 |    0          |     14547   | 0.132612    |
| 11 | rbf_svm/ovo     | balanced | none | min_recall |       280 |    0.0348485  |      1657.5 | 7.40099e-28 |
