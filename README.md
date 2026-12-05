# stock-forecast

"Stock" here means **inventory** (what is on the shelf), not equities. This is demand forecasting and reorder planning for a small business: a retail shop, a cafe or a parts counter.

[![CI](https://github.com/chasebuilds/stock-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/chasebuilds/stock-forecast/actions/workflows/ci.yml)

Give it a sales history and an item list. It classifies each SKU's demand pattern, backtests a set of forecasting methods and keeps the best one per SKU, sets safety stock for a service target, and tells you what to order this week. Then it checks the whole pipeline honestly: it refits on data before a held-out period and runs a day-by-day inventory simulation against the demand that actually came.

Every forecasting method, the normal loss function and the inverse normal CDF are written from scratch on numpy. numpy is the only runtime dependency.

![Report overview](docs/report-overview.png)

| Forecasts with 90% intervals | Holdout simulation |
|---|---|
| ![Forecasts](docs/report-forecasts.png) | ![Simulation](docs/report-simulation.png) |

The report is one self-contained HTML file: frosted-glass panels, inline SVG charts, no external scripts.

## Install

```bash
git clone https://github.com/chasebuilds/stock-forecast
cd stock-forecast
python -m pip install -e ".[dev]"     # Python 3.11+
```

## Usage

```bash
stock-forecast generate --out data --skus 60          # synthetic sales.csv + items.csv
stock-forecast classify --sales data/sales.csv         # Syntetos-Boylan class, ABC-XYZ
stock-forecast backtest --sales data/sales.csv         # MASE / RMSSE / bias / pinball by class and method
stock-forecast forecast --sales data/sales.csv --out out/forecast.csv
stock-forecast plan     --sales data/sales.csv --items data/items.csv --out out/plan.csv --json out/plan.json
stock-forecast simulate --sales data/sales.csv --items data/items.csv --holdout 13
stock-forecast report   --sales data/sales.csv --items data/items.csv --out out/report.html
```

`python -m stock_forecast ...` works too. Common options:

| Option | Default | Meaning |
|---|---|---|
| `--freq auto\|D\|W\|M` | auto | Planning bucket. Daily input plans weekly; monthly stays monthly. |
| `--stockouts impute\|exclude\|none` | impute | How to treat censored sales on stockout days (below). |
| `--service 0.95` | 0.95 | Service target. |
| `--service-type fill\|csl` | fill | Fill rate (beta) or cycle service level (alpha). |
| `--policy sQ\|RS` | sQ | Continuous review (s, Q) or periodic review (R, S). |
| `--review-days 7` | 7 | R for the (R, S) policy. |

### Input files

`sales.csv` (granularity is detected: daily, weekly or monthly; missing dates count as zero sales)

```
date,sku,qty,price,stockout
2025-03-03,CAF-001,14,4.10,0
2025-03-04,CAF-001,0,4.10,1
```

`price` and `stockout` are optional. Monthly dates may be `2025-03` or any day in the month.

`items.csv`

```
sku,name,lead_time_mean,lead_time_sd,unit_cost,holding_rate,order_cost,moq,case_pack,on_hand,on_order
CAF-001,Marrowby Oat Milk 1L,7,1.5,2.10,0.25,20,12,12,40,0
```

Lead times are in days. `holding_rate` is per year as a fraction of unit cost. Without `on_hand` the plan still gives reorder points and lot sizes but cannot say how much to order now.

## How it works

1. **Aggregate.** Detect granularity (dates at least 28 days apart are monthly; same weekday at least 7 apart is weekly; otherwise daily), fill missing dates with zero, aggregate to the planning bucket, and drop incomplete periods at either end. Each SKU's series starts at its first sale, so new products get a short history instead of a run of fake zeros.
2. **Stockouts.** Sales on a stockout day are censored: you only see what was on the shelf.
   - `impute` replaces a stockout day with the mean of the same weekday over the previous four uncensored weeks (weekly or monthly input: up to two uncensored neighbours each side), never below what was sold. Good when stockouts are common, so dropping them would lose a lot of history, and demand is regular enough for a neighbour average to mean something.
   - `exclude` drops stockout days and estimates the period from the rate on its uncensored days. A period with no uncensored day is missing: skipped when scoring, carried forward for the recursions. Good when you do not trust any estimate of lost sales; it invents nothing, at the cost of noisier periods.
   - `none` treats sales as demand. Biased low whenever stockouts happen; kept for comparison.
3. **Classify** each SKU (Syntetos-Boylan, below), test for seasonality, and pick the candidate methods for its class.
4. **Backtest** every candidate with a rolling origin: 12 origins two periods apart, 4-period horizon (weekly). The method with the lowest mean MASE wins.
5. **Forecast** with the winner, with 90% intervals: empirical quantiles of the backtest errors for smooth and erratic items, a bootstrap for intermittent and lumpy ones.
6. **Plan** safety stock, reorder point (or order-up-to level), and lot size, then the order for this week.
7. **Simulate** the policy day by day over a holdout and report the fill rate it actually achieved.

### Demand classes (Syntetos-Boylan)

```
ADI = periods / periods with non-zero demand
CV2 = (standard deviation / mean of the non-zero demand sizes)^2

ADI <  1.32 and CV2 <  0.49   smooth        -> naive, seasonal naive, MA, SES, Holt, damped Holt (+ Holt-Winters if seasonal)
ADI <  1.32 and CV2 >= 0.49   erratic       -> same as smooth
ADI >= 1.32 and CV2 <  0.49   intermittent  -> naive, seasonal naive, MA, SES, Croston, SBA, TSB
ADI >= 1.32 and CV2 >= 0.49   lumpy         -> same as intermittent
```

Cutoffs from Syntetos, A. A., Boylan, J. E. and Croston, J. D. (2005), "On the categorization of demand patterns", *Journal of the Operational Research Society* 56(5), 495-503.

**ABC-XYZ.** ABC by annual consumption value (forecast annual units times unit cost): items making up the first 80% of value are A, the next 15% B, the rest C. XYZ by the coefficient of variation of period demand: X up to 0.5, Y up to 1.0, Z above. These cutoffs are common conventions, not a standard.

### Forecast methods

All in `src/stock_forecast/methods.py`. Smoothing parameters are fitted by minimizing in-sample one-step squared error (golden-section search for SES, a bounded Nelder-Mead for the rest, a small grid for Croston, SBA and TSB).

```
Naive            f(t+h) = y(t)
Seasonal naive   f(t+h) = y(t+h-m*(floor((h-1)/m)+1))
Moving average   f(t+h) = mean of the last k values, k in {3,4,6,8,13} chosen in-sample
SES              l(t) = l(t-1) + alpha*(y(t) - l(t-1));              f(t+h) = l(t)
Holt (damped)    l(t) = alpha*y(t) + (1-alpha)*(l(t-1) + phi*b(t-1))
                 b(t) = beta*(l(t) - l(t-1)) + (1-beta)*phi*b(t-1);  f(t+h) = l(t) + (phi + ... + phi^h)*b(t)
Holt-Winters     additive:       l(t) = alpha*(y(t) - s(t-m)) + (1-alpha)*(l(t-1) + b(t-1))
                                 s(t) = gamma*(y(t) - l(t-1) - b(t-1)) + (1-gamma)*s(t-m)
                                 f(t+h) = l(t) + h*b(t) + s(t+h-m*(k+1)),  k = floor((h-1)/m)
                 multiplicative: l(t) = alpha*y(t)/s(t-m) + (1-alpha)*(l(t-1) + b(t-1))
                                 s(t) = gamma*y(t)/(l(t-1) + b(t-1)) + (1-gamma)*s(t-m)
Croston          at each non-zero demand: z += alpha*(y - z), p += alpha*(q - p);  f = z / p
SBA              f = (1 - alpha/2) * z / p
TSB              every period: pr += beta*(1[y>0] - pr);  when y > 0: z += alpha*(y - z);  f = pr * z
```

Seasonality: the period m is 52 for weekly data (7 for daily, 12 for monthly). A SKU is seasonal when it has two full seasons and the autocorrelation of the linearly detrended series at lag m is above both 0.3 and the 95% white-noise bound 1.96/sqrt(n).

References: Croston (1972), *Operational Research Quarterly* 23(3); Syntetos and Boylan (2005), *International Journal of Forecasting* 21(2) for SBA; Teunter, Syntetos and Babai (2011), *European Journal of Operational Research* 214(3) for TSB; Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, for the exponential smoothing forms.

### Accuracy metrics

Scaled by the in-sample one-step naive error, as in the M5 competition, so they compare across SKUs (Hyndman and Koehler 2006):

```
MASE   = mean|y - f| / mean|y(t) - y(t-1)|          (primary; below 1 beats in-sample naive)
RMSSE  = sqrt( mean (y - f)^2 / mean (y(t) - y(t-1))^2 )
Bias   = mean(f - y) / mean|y(t) - y(t-1)|           (positive means over-forecasting)
SPL    = mean over q in {.05,.25,.5,.75,.95} of pinball_q / mean|y(t) - y(t-1)|
         pinball_q = mean max(q*(y - f_q), (q-1)*(y - f_q))
```

In the backtest the pinball loss uses leave-one-origin-out intervals, so no origin is scored with its own errors.

### Prediction intervals

- **Empirical** (smooth, erratic): backtest errors at step k are divided by sqrt(k) and pooled; the interval at step k is the forecast plus sqrt(k) times the pooled error quantiles, floored at zero.
- **Bootstrap** (intermittent, lumpy): resample periods from the last 52, rescale each path to the point forecast's level, and take quantiles per step.

### Safety stock and reorder point

```
mu      mean demand per period (forecast over the lead time)
sigma   forecast error sd per period (from backtest errors, not the demand sd)
L, sL   lead time mean and sd, in periods
R       review period (0 for continuous review)

protection interval  P = L (s, Q)   or   L + R (R, S)
lead-time demand     mean = mu * P,   sd = sqrt(P * sigma^2 + mu^2 * sL^2)

cycle service level  SS = z * sd,   z = Phi^-1(alpha)
fill rate            find k with G(k) = (1 - beta) * Q / sd,   SS = k * sd   (Q = mu*R for (R, S))
                     G(k) = phi(k) - k * (1 - Phi(k))        standard normal loss function
reorder point        s = ceil(mean + SS)        order-up-to level S = ceil(mean + SS)
EOQ                  sqrt(2 * D * S_order / (h * c))   D annual demand, h holding rate, c unit cost
lot size             round EOQ up to at least the MOQ, then up to whole cases
```

For intermittent and lumpy items under a cycle service target the reorder point is the bootstrap alpha-quantile of lead-time demand, since a normal lead-time demand fits them badly. Safety stock is never negative: when a large lot reaches the fill-rate target on its own, the plan holds none. The inverse normal CDF is Acklam's rational approximation with one Halley refinement step (about 1e-15 accurate); the CDF uses `math.erfc`.

**This week's order.** Inventory position = on hand + on order. (s, Q): if the position is at or below s, order enough whole lots to get above it. (R, S): order up to S, rounded to MOQ and case pack.

### Simulation

Each simulated day: receive orders due today, serve demand from stock (unmet demand is lost, as in a shop), then review. Each order's lead time is drawn from a normal with the item's mean and sd, rounded, at least one day. Reorder points are recomputed weekly from the forecast made at the start of the holdout; the model is not refit during the holdout. The books always balance: start + receipts - sold = end (a test checks it).

## Evaluation

`python eval/run_eval.py` builds a synthetic portfolio of 100 SKUs (three years of daily sales, weekly planning), fits on everything before the last 13 weeks, and scores the holdout against the generator's true demand. Full output: [eval/results.md](eval/results.md). Runtime is about a minute.

> **Read this first.** The data is synthetic, and one author wrote both the generator and the models. The generator's patterns (Poisson noise, sine seasonality, Bernoulli intermittency) are exactly what these methods were built for, so real shop data will be harder. These numbers show the pipeline is wired correctly and behaves sensibly; they are not a benchmark.

**Holdout accuracy** (13 weeks, out of sample, mean MASE per SKU; `geo rel` is the geometric mean of selected over seasonal naive):

| Class | SKUs | Selected | Seasonal naive | Naive | SES | geo rel vs snaive | Beats snaive |
|---|---:|---:|---:|---:|---:|---:|---:|
| smooth | 71 | 0.956 | 1.139 | 1.245 | 1.099 | 0.798 | 52/71 |
| erratic | 7 | 0.842 | 0.922 | 0.752 | 0.830 | 0.940 | 2/7 |
| intermittent | 14 | 1.018 | 0.964 | 1.151 | 1.010 | 1.015 | 4/14 |
| lumpy | 8 | 1.088 | 1.382 | 0.400 | 0.824 | 0.744 | 5/8 |
| **all** | **100** | **0.967** | 1.119 | 1.129 | 1.046 | 0.831 | 63/100 |

What this says:
- On smooth items (most of the portfolio) per-SKU selection clearly beats the seasonal naive baseline and plain SES.
- On intermittent items selection is no better than seasonal naive or SES. The Croston family wins the backtest but not the holdout by MASE.
- On lumpy items the plain naive forecast "wins". Its last value is usually zero, and MASE rewards forecasting zero when most holdout weeks are zero. That is a known weakness of MASE on intermittent demand, not a sign naive is a good stocking forecast.
- With 6 backtest origins instead of 12, selection was noisier and overall holdout MASE was 1.073, worse than SES alone. The default is 12 for that reason.

**Inventory simulation** over the same 13 weeks (target 95%, lost sales, random lead times):

| Policy, target | Fill by volume | Mean fill per SKU | SKUs at target | Avg stock at cost |
|---|---:|---:|---:|---:|
| (s, Q), fill rate 95% | 0.965 | 0.956 | 79/100 | $124,910 |
| (R, S) weekly, fill rate 95% | 0.966 | 0.964 | 84/100 | $86,078 |
| (s, Q), cycle service 95% | 0.984 | 0.981 | 88/100 | $151,839 |

By class under (s, Q) with a 95% fill-rate target: smooth 0.976, intermittent 0.912, erratic 0.819, lumpy 0.713 (fill by volume). The overall target is met, but **erratic and lumpy items fall well short**. Their demand comes in occasional bulk orders, and a normal lead-time demand built from per-period error variance underestimates how big a single bulk order can be. For those items, use a cycle service target (bootstrap reorder point) or set their stock by hand.

**Stockout handling** (26 SKUs with stockouts in training): imputing cuts the gap between the cleaned history and true demand from 2.2% to 0.6% (exclude: 0.3%) and the holdout forecast bias from -5.2% to -3.1%. Holdout MASE barely moves, because the generated stockout episodes are short and spread over three years.

## Tests

```bash
pytest -q        # 74 tests, about 15 s
ruff check .
```

The tests check each method against small hand-computed cases (SES with a known alpha, Croston and SBA on a known sequence, TSB, Holt, and the Holt-Winters equations on a six-point series), the normal CDF, inverse CDF and loss function against reference values, safety stock, EOQ and rounding against worked examples, MASE and the other metrics, the classification cutoffs at their boundaries, granularity detection and the stockout modes on small CSVs, sim conservation (start + receipts - sold = end), determinism of the generator and the pipeline, and every CLI command. If statsmodels is installed, SES and Holt-Winters fits with fixed parameters are cross-checked against it (otherwise skipped). The in-sample fitted values match statsmodels 0.15 to 1e-6. Forecasts match for steps 1 to m-1. At step h = m this package uses the latest seasonal estimate, as in the textbook formula above, while statsmodels gives a slightly different value, so that step is not compared.

## Limits

- **No causal drivers.** Price, promotions, weather and holidays are not inputs. A promotion shows up as a spike the models cannot explain.
- **Stationary lead times.** Lead time is a normal with a fixed mean and sd per item; supplier changes and seasonal delays are not modelled.
- **Single echelon.** One stock point. No warehouses, transfers or shared supplier constraints (truckloads, joint orders).
- **Normal lead-time demand** under the fill-rate formula, which the evaluation shows is too optimistic for erratic and lumpy items.
- **Per-SKU selection is noisy** on short histories; new products with little history fall back to SES with in-sample error intervals.
- **Lost sales in the sim, backorders in the formulas.** The textbook safety stock formulas assume backorders; the simulation uses lost sales, which suits a shop but makes the comparison approximate.
- **Not a substitute for an ERP** or for a buyer who knows the business. It is a planning aid that shows its working.

## Project layout

```
src/stock_forecast/
  data.py        CSV reading, granularity detection, stockout handling, aggregation
  classify.py    Syntetos-Boylan and ABC-XYZ
  methods.py     forecasting methods
  optimize.py    Nelder-Mead and golden-section search
  backtest.py    seasonality test, rolling-origin backtest, intervals
  metrics.py     MASE, RMSSE, bias, scaled pinball
  stats.py       normal pdf, cdf, inverse cdf, loss function
  inventory.py   safety stock, reorder point, EOQ, rounding
  sim.py         daily (s, Q) and (R, S) simulation
  pipeline.py    end-to-end analysis, plan, holdout simulation
  report.py      HTML report
  generate.py    synthetic data (fictional items)
  cli.py         command line
eval/            run_eval.py, results.md, results.json
tests/           pytest suite
docs/            report screenshots
```

All item names and brands in the generator are made up.

## Related projects

- [cycle-count](https://github.com/chasebuilds/cycle-count): inventory cycle counting, ABC/XYZ classes and count variance
- [mrp-lite](https://github.com/chasebuilds/mrp-lite): material requirements planning with lot sizing and pegging
- [price-elastic](https://github.com/chasebuilds/price-elastic): price elasticity, promo lift and markdown planning

## License

MIT, see [LICENSE](LICENSE).
