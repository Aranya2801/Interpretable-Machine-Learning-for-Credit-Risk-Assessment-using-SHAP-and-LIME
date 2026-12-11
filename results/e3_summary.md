| model | pair | n | feature_agreement | sign_agreement | rank_corr | reason_jaccard | top_reason_match |
|---|---|---|---|---|---|---|---|
| gbm | tree_shap vs permutation_shap | 625 | 0.937 | 0.937 | 0.977 | 0.901 | 0.938 |
| gbm | tree_shap vs lime | 625 | 0.669 | 0.669 | 0.758 | 0.685 | 0.730 |
| gbm | tree_shap vs lime_nodisc | 625 | 0.621 | 0.621 | 0.658 | 0.598 | 0.749 |
| gbm | permutation_shap vs lime | 625 | 0.662 | 0.662 | 0.741 | 0.666 | 0.715 |
| gbm | permutation_shap vs lime_nodisc | 625 | 0.606 | 0.606 | 0.634 | 0.576 | 0.710 |
| gbm | lime vs lime_nodisc | 625 | 0.784 | 0.784 | 0.762 | 0.679 | 0.797 |
| logit | exact_shap vs lime | 643 | 0.557 | 0.557 | 0.649 | 0.573 | 0.630 |
| logit | exact_shap vs lime_nodisc | 643 | 0.553 | 0.553 | 0.694 | 0.503 | 0.647 |
| logit | lime vs lime_nodisc | 643 | 0.617 | 0.617 | 0.764 | 0.675 | 0.663 |
| both | logit exact_shap vs gbm tree_shap | 586 | 0.696 | 0.690 | 0.764 | 0.630 | 0.782 |
| both | logit exact_shap vs gbm permutation_shap | 586 | 0.695 | 0.688 | 0.773 | 0.634 | 0.771 |
