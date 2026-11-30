# Evaluation: gbm (seed 0, margin 0.05)

Leave-one-template-out. Mean and standard deviation across the held-out templates.

| Metric | Mean | Std |
|---|---|---|
| total_speedup | 1.657 | 0.956 |
| geo_mean_speedup | 1.936 | 1.313 |
| selection_accuracy | 0.479 | 0.326 |
| regression_rate | 0.188 | 0.225 |

Baseline: one fixed hint set chosen on the training templates.

| Metric | Mean | Std |
|---|---|---|
| total_speedup | 1.536 | 1.068 |
| geo_mean_speedup | 1.830 | 1.544 |
| selection_accuracy | 0.417 | 0.336 |
| regression_rate | 0.250 | 0.217 |

| Held-out template | Queries | Total speedup | Geo-mean speedup | Accuracy | Regressions | Baseline total speedup |
|---|---|---|---|---|---|---|
| category_lines | 8 | 3.428 | 4.477 | 0.375 | 0.000 | 3.815 |
| customer_lookup | 8 | 1.000 | 1.000 | 0.500 | 0.000 | 0.958 |
| customer_orders | 8 | 0.925 | 0.712 | 0.000 | 0.500 | 1.085 |
| price_band | 8 | 1.728 | 1.814 | 1.000 | 0.000 | 1.714 |
| segment_big_orders | 8 | 0.633 | 0.949 | 0.250 | 0.500 | 0.654 |
| two_categories_qty | 8 | 2.227 | 2.664 | 0.750 | 0.125 | 0.987 |
