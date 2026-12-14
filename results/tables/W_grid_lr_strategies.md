**Main grid, LR strategies, paired Wilcoxon (a - b)**

|    | a   | b       | metric   |   n_pairs |   median_diff |   statistic |     p_value |
|---:|:----|:--------|:---------|----------:|--------------:|------------:|------------:|
|  0 | ova | softmax | macro_f1 |       225 |   -0.00347342 |        4583 | 3.88251e-14 |
|  1 | ovo | softmax | macro_f1 |       225 |    0          |       10049 | 0.902165    |
|  2 | ova | ovo     | macro_f1 |       225 |   -0.00484908 |        5755 | 1.79933e-12 |
|  3 | ova | softmax | ece      |       225 |    0.00604613 |        9621 | 0.00156379  |
|  4 | ovo | softmax | ece      |       225 |    0.00412975 |        8210 | 4.10454e-06 |
|  5 | ova | ovo     | ece      |       225 |    0.00262067 |       12194 | 0.59582     |
|  6 | ova | softmax | log_loss |       225 |    0.00553032 |        6459 | 1.58174e-10 |
|  7 | ovo | softmax | log_loss |       225 |    0.00264565 |        5838 | 2.02789e-12 |
|  8 | ova | ovo     | log_loss |       225 |    0.00276356 |        9384 | 0.000661578 |
