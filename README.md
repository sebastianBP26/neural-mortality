# neural-mortality

Forecasting Mexican mortality with neural networks, benchmarked against Lee-Carter and CONAPO's official projections.

## Overview

This project builds an end-to-end, reproducible pipeline that models age-specific mortality rates for Mexico and compares three approaches:

1. **Lee-Carter** — the canonical actuarial model (SVD + random walk with drift).
2. **Neural networks** — an MLP with embeddings for age/year/sex, and an LSTM that learns temporal dynamics directly from the rate matrix.
3. **CONAPO's official projection** — the government's published forecast.

Forecasted rates are translated into actuarial quantities (life expectancy, annuity pricing) so the comparison has real-world stakes, not just error metrics.

Only public Mexican data is used.

## Data

Source: [CONAPO](https://www.gob.mx/conapo) — *Conciliación Demográfica de México 1950-2019* and *Proyecciones de la Población 2020-2070*.

| Dataset | Content |
|---|---|
| Deaths, 1950–2070 | Annual deaths by year, state, sex, and age (0–109) |
| Mid-year population, 1950–2070 | Population as of June 30, by year, state, sex, and age |

The central mortality rate is computed as:

```
m(x,t) = deaths(x,t) / mid_year_population(x,t)
```

modeled on `log m(x,t)`.

**Three data regimes matter here:**

| Period | Nature | Use |
|---|---|---|
| 1970–2019 | Reconciled, corrected-for-underreporting estimates | Training and validation |
| 2020–2021 | Calibrated to observed COVID mortality | Out-of-sample stress test, excluded from fitting |
| 2022–2070 | Pure projection, no observed data behind it | Benchmark (official forecast) |

A secondary source, INEGI's *Estadísticas de Defunciones Registradas* (raw, unreconciled, from 1990), is used in a separate notebook to show how much the government's reconciliation corrects the raw counts, and at which ages.

## Repository structure

```
neural-mortality/
├─ data/raw/            # CONAPO CSVs as downloaded
├─ data/processed/      # m(x,t) matrices ready for modeling
├─ src/
│  ├─ data.py           # loading, merging, matrix construction
│  ├─ lee_carter.py     # classical baseline (SVD + random walk with drift)
│  ├─ nn_models.py      # MLP with embeddings, LSTM
│  ├─ actuarial.py      # qx, life table, e0, annuities
│  └─ backtest.py       # temporal split and metrics
├─ notebooks/           # 01_eda … 04_results
├─ app/streamlit_app.py # interactive dashboard
├─ NOTES.md             # working log
└─ README.md
```

## Models

**Lee-Carter**

```
log m(x,t) = a_x + b_x * k_t
```

`a_x` is the average age profile, `k_t` a single time index summarizing overall mortality that year, `b_x` each age's sensitivity to `k_t`. Fit via SVD on the centered matrix; `k_t` is then projected as a random walk with drift.

**MLP with embeddings**

Input `(age, year, sex)` → learned embeddings → concatenation → dense layers → predicted `log m`. Conceptually, this is Lee-Carter's rank-1 factorization generalized to a higher-rank, nonlinear embedding.

**LSTM**

Input: the last 10 years of the full log-rate vector (101 dimensions). Output: next year's vector. Learns temporal dynamics without imposing Lee-Carter's rigid structure.

Uncertainty for both networks is estimated by training multiple random seeds and looking at the resulting distribution of forecasts.

## Results

*To be filled in as the project progresses.*

| Model | MSE (log m, validation) | e₀ 2040 | ä₆₅ (i=4%) | 2020–21 error |
|---|---|---|---|---|
| Lee-Carter | | | | |
| MLP + embeddings | | | | |
| LSTM | | | | |
| CONAPO official | | | | |

## What didn't work

*To be documented as the project progresses.*

## Status

- [x] Data sources identified and validated
- [x] CONAPO datasets downloaded (deaths and population, 1970–2070)
- [x] Real-data / projection boundary identified
- [ ] `m(x,t)` matrix built and visually validated
- [ ] Lee-Carter baseline
- [ ] MLP with embeddings
- [ ] LSTM
- [ ] Actuarial translation (life tables, annuities)
- [ ] Streamlit dashboard
- [ ] Final write-up

## Reproducing

```bash
git clone https://github.com/<your-username>/neural-mortality.git
cd neural-mortality
pip install -r requirements.txt
```

*(Requirements file and run instructions to be added once the pipeline is finalized.)*

## License

MIT
