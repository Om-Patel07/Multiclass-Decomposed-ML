**A4 OvA normalization, log_loss**

| dataset             | ('none', 'softmax_logits')   | ('none', 'sum_norm')   |
|:--------------------|:-----------------------------|:-----------------------|
| dry_bean            | 0.230 ± 0.014                | 0.244 ± 0.012          |
| glass               | 1.376 ± 0.103                | 1.082 ± 0.077          |
| syn_balanced_high   | 1.240 ± 0.019                | 1.232 ± 0.016          |
| syn_balanced_low    | 0.276 ± 0.052                | 0.412 ± 0.078          |
| syn_balanced_medium | 0.828 ± 0.019                | 0.865 ± 0.034          |
| syn_moderate_high   | 1.118 ± 0.014                | 1.068 ± 0.015          |
| syn_moderate_low    | 0.157 ± 0.012                | 0.190 ± 0.004          |
| syn_moderate_medium | 0.765 ± 0.021                | 0.727 ± 0.029          |
| syn_severe_high     | 0.806 ± 0.022                | 0.701 ± 0.023          |
| syn_severe_low      | 0.117 ± 0.022                | 0.118 ± 0.016          |
| syn_severe_medium   | 0.554 ± 0.026                | 0.484 ± 0.024          |
| wine                | 0.101 ± 0.027                | 0.196 ± 0.051          |
