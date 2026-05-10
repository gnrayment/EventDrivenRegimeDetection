# Event-Driven Regime Detection in FX

> *Fixed-interval features assume markets evolve in clock time. They don't.*

This project tests whether features derived from **Directional Change (DC) events** — a framework that samples markets in *intrinsic time* — produce statistically significantly better FX regime classification than equivalent calendar-time features.

The null hypothesis is no difference. We reject it (or fail to) using the **Diebold-Mariano test** with Newey-West HAC standard errors — not just a higher accuracy number.

---

## Research question

Do DC-derived features outperform fixed-interval features for classifying FX market regimes (trending, mean-reverting, choppy) across EURUSD, GBPUSD, and USDJPY over 2010–2023?

---

## What is a DC event?

A DC event fires when price moves by threshold θ from the last confirmed extreme. The price series is represented not as a time series but as a sequence of alternating upturn/downturn events. Between confirmed events is an **overshoot** — the excess move before the next reversal.

```
Price
  │          extreme
  │         /
  │        /  ← DC upturn confirmed here (moved θ from prior low)
  │       /
  │ ─ ─ / ─ ─ ─ ─ ─ prior extreme + θ  (threshold)
  │    /  overshoot→ \
  │   /               \
  └───────────────────────────► time (intrinsic)
```

The key insight: DC events adapt to market activity. In volatile trending markets, events fire rapidly; in quiet choppy markets, they are sparse. Fixed-interval sampling treats these identically.

---

## Pipeline

```
Raw 1-min FX prices
        │
        ├──► DC event FSM (dc_events.py)
        │         └──► DC features: TMV, R, inter-event time, coastal count, event freq
        │
        ├──► Fixed-interval pipeline (features.py)
        │         └──► Fixed features: returns, realised vol, autocorr, Hurst, vol ratio
        │
        ├──► Hurst-based regime labels (labels.py)  ← independent of both feature sets
        │         H < 0.45 → mean-reverting
        │         0.45–0.55 → choppy
        │         H > 0.55  → trending
        │
        ├──► Walk-forward classification (classifier.py)
        │         LR / Random Forest / XGBoost
        │         6-month expanding window, 1-month test steps
        │
        └──► Evaluation (evaluation.py)
                  Diebold-Mariano significance test
                  SHAP feature importance
                  Threshold sensitivity (θ ∈ {0.05%, 0.1%, 0.25%, 0.5%})
```

---

## Key results

*(Populated after running the full pipeline — see `results/`)*

| Pair | Model | DC log-loss | Fixed log-loss | DM stat | p-value |
|------|-------|------------|----------------|---------|---------|
| EURUSD | XGBoost | — | — | — | — |
| GBPUSD | XGBoost | — | — | — | — |
| USDJPY | XGBoost | — | — | — | — |

---

## Project structure

```
src/
  dc_events.py    — DC FSM: extract events, compute TMV/R/inter-event time
  features.py     — Build DC and fixed-interval feature matrices
  labels.py       — Hurst-based regime labelling & validation
  classifier.py   — Walk-forward CV with LR / RF / XGBoost
  evaluation.py   — Diebold-Mariano test, SHAP, threshold sensitivity

notebooks/
  demo.ipynb      — Interactive demo with θ slider

data/
  raw/            — Cached Parquet files (gitignored)

results/
  figures/        — Regime label charts
  shap/           — SHAP summary plots
  metrics/        — Per-fold CSV results
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the interactive demo (fetches data on first run — ~30 min)
jupyter notebook notebooks/demo.ipynb
```

---

## Limitations

- **Hurst circularity**: the Hurst exponent appears in both the label construction (long-window, for labelling) and the fixed-interval feature set (shorter window, for classification). To be rigorous these use different window lengths and the labelling Hurst is held out of the feature set.
- **Bi5 decoder assumptions**: the community bi5 decoder has not been validated against Dukascopy's official JForex output. Tick data users should verify against a known reference.
- **Threshold sensitivity**: results at θ = 0.05% are noisy due to the high event rate generating correlated features. The stable range is θ ∈ [0.1%, 0.5%].
- **Label stationarity**: the Hurst-based regime labels are not stationary — the Hurst estimator itself has a rolling warm-up period of ~500 bars (~8 hours). The first 500 bars per pair are discarded.
- **Transaction costs not modelled**: this is a classification study, not a strategy. Any trading application would need to account for spread, slippage, and regime persistence.

---

## References

- Glattfelder, J., Dupuis, A., & Olsen, R. (2011). *Patterns in high-frequency FX data: discovery of 12 empirical scaling laws.* Quantitative Finance.
- Golub, A., Glattfelder, J., & Olsen, R. (2016). *The Alpha Engine: Designing an Automated Trading Algorithm.*
- Diebold, F. & Mariano, R. (1995). *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics.
- Mandelbrot, B. (1975). *Limit theorems on the self-normalized range for weakly and strongly dependent processes.*
- Lo, A. (1991). *Long-term memory in stock market prices.* Econometrica.
