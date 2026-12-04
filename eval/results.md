# Evaluation results

Synthetic portfolio: 100 SKUs, three years of daily sales aggregated to weeks, seed 42. Models are fit on everything before the last 13 weeks; the holdout is scored against the generator's true demand (sales on stockout days are censored in the training data).

**Honesty note.** The data is synthetic and one author wrote both the generator and the models. The generator's archetypes (Poisson noise, sine seasonality, Bernoulli intermittency) are exactly the patterns these methods were designed for, so real shop data will be harder. Treat this as a check that the pipeline is wired correctly, not as a benchmark.

Demand classes found: smooth 71, erratic 7, intermittent 14, lumpy 8. Methods selected: naive 8, snaive 12, ma 14, ses 20, holt 7, holt_damped 22, hw_add 8, hw_mul 4, sba 3, tsb 2.

## 1. Holdout accuracy (out of sample, 13 weeks)

Mean MASE per SKU (scaled by the in-sample naive error). `geo rel` is the geometric mean of selected / seasonal naive; below 1 means the selected method beats the seasonal naive baseline.

| Class | SKUs | Selected | Seasonal naive | Naive | SES | geo rel vs snaive | Beats snaive | Scaled pinball |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth | 71 | 0.956 | 1.139 | 1.245 | 1.099 | 0.798 | 52/71 | 0.294 |
| erratic | 7 | 0.842 | 0.922 | 0.752 | 0.830 | 0.940 | 2/7 | 0.248 |
| intermittent | 14 | 1.018 | 0.964 | 1.151 | 1.010 | 1.015 | 4/14 | 0.328 |
| lumpy | 8 | 1.088 | 1.382 | 0.400 | 0.824 | 0.744 | 5/8 | 0.205 |
| all | 100 | 0.967 | 1.119 | 1.129 | 1.046 | 0.831 | 63/100 | 0.289 |

## 2. Rolling-origin backtest MASE by class and method

Twelve origins, two weeks apart, four-week horizon, before the holdout. `selected` is scored on the same windows it was chosen on, so it is optimistic by construction; section 1 is the fair number.

| Class | naive | snaive | ma | ses | holt | holt_damped | hw_add | hw_mul | croston | sba | tsb | selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smooth (n=64) | 1.060 | 1.105 | 0.886 | 0.865 | 0.878 | 0.838 | 0.877 | 0.879 | - | - | - | 0.774 |
| erratic (n=7) | 1.154 | 1.052 | 0.933 | 0.909 | 0.964 | 0.904 | - | - | - | - | - | 0.864 |
| intermittent (n=14) | 1.070 | 1.001 | 0.972 | 0.975 | - | - | - | - | 0.948 | 0.909 | 0.930 | 0.755 |
| lumpy (n=8) | 1.008 | 0.870 | 0.913 | 0.965 | - | - | - | - | 0.947 | 0.933 | 0.895 | 0.719 |

## 3. Inventory simulation over the holdout

Daily simulation, lost sales, normal random lead times, target 95%. Policy parameters come from the pre-holdout forecast and are not refit during the holdout.

| Policy, target | Fill by volume | Mean fill per SKU | SKUs at target | Avg stock at cost | Stockout days |
|---|---:|---:|---:|---:|---:|
| (s, Q), fill rate 95% | 0.965 | 0.956 | 79/100 | $124,910 | 215 |
| (R, S) weekly, fill rate 95% | 0.966 | 0.964 | 84/100 | $86,078 | 259 |
| (s, Q), cycle service 95% | 0.984 | 0.981 | 88/100 | $151,839 | 90 |

Fill rate by class, (s, Q) with a 95% fill-rate target:

| Class | SKUs | Fill by volume | Mean fill | At target |
|---|---:|---:|---:|---:|
| erratic | 7 | 0.819 | 0.864 | 2/7 |
| intermittent | 14 | 0.912 | 0.941 | 11/14 |
| lumpy | 8 | 0.713 | 0.898 | 5/8 |
| smooth | 71 | 0.976 | 0.975 | 61/71 |

## 4. Stockout handling

SKUs that had stockouts in training. `History gap` is how far the cleaned training history is from the true demand in total; `bias` is (sum of forecast - sum of true demand) / true demand over the holdout.

| Mode | SKUs | History gap | Holdout MASE | Holdout bias |
|---|---:|---:|---:|---:|
| none | 26 | 0.022 | 1.007 | -0.052 |
| exclude | 26 | 0.003 | 1.121 | -0.052 |
| impute | 26 | 0.006 | 1.008 | -0.031 |

Imputing or excluding stockout days removes most of the downward bias in the history. The effect on the 13-week forecast is small here because the generated stockout episodes are short (3 to 10 days) and spread over three years, so few of them sit in the recent data the smoothing methods weight most. Differences in holdout MASE between modes are within the noise of per-SKU method selection.

Runtime: 55.0 s on one desktop core.
