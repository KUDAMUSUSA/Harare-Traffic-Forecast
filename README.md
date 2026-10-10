# Urban traffic flow forecasting for Harare

Code for the BCom Honours (Data Science and Informatics) project *Urban traffic flow forecasting
for Harare using time-series machine learning models*. It covers the full CRISP-DM pipeline:
data acquisition, generation, quality assessment, cleaning, integration, feature engineering,
statistical analysis, five forecasting models, tuning, rolling-origin evaluation, the
Objective 4 analysis, and deployment as a web service with a dashboard.

## 1. Setup

Python 3.10 or later, a standard laptop, no GPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run the pipeline

```bash
python run_pipeline.py --quick     # smoke test, about 3 minutes
python run_pipeline.py             # full run, about 45-60 minutes on 2 cores
```

The first full run downloads the hourly rainfall for Harare (1 January - 30 June 2025) from
the Open-Meteo historical weather API and caches it in `data/raw/`. **Run it with internet
access.** `--offline-rain` substitutes a stand-in rainfall series for testing without internet;
the log and `outputs/run_manifest.json` then show `rain_source: stand-in`, and those results
must not be reported.

Stages can be run on their own, in order:
`data eda tune backtest rain analysis sensitivity deploy figures manifest`

```bash
python run_pipeline.py --stages backtest analysis figures
```

### Using measured readings

If real corridor readings become available (camera system, probe data, manual counts),
put them in a CSV with the columns `timestamp, corridor, avg_speed_kmh, vehicle_count`
and run:

```bash
python run_pipeline.py --raw-feed path/to/readings.csv
```

Every stage from quality assessment onwards runs unchanged. The oracle comparison, the
incident analysis and the sensitivity analysis are skipped, because they need the known
data-generating process.

### Extended experiment: 18 months of data

After the main study has run, test whether a longer record improves the forecasts:

```bash
python run_extended.py --quick     # test run, a few minutes
python run_extended.py             # full run, about 2 hours on a laptop
```

It generates the same calibrated data for January 2025 to June 2026 (with real rainfall)
in `runs/extended/`, reuses the main study's tuned hyperparameters, and tests each model on
four 2026 blocks twice: with the full 14-17 months of history (LONG) and with only as much
history as the main study had (SHORT, 68-166 days). The main study's files are not changed.
Results: `runs/extended/outputs/extended_report.txt`,
`runs/extended/outputs/tables/extended_comparison.csv` and
`runs/extended/outputs/figures/extended_history_length.png`.

### Comparing two runs (e.g. laptop and Colab)

```bash
python compare_runs.py . path/to/other_run --names Laptop Colab
```

## 3. Outputs

| Path | Content |
|---|---|
| `data/raw/` | rainfall download, holiday calendar, raw camera-style feed, source manifest |
| `data/interim/` | ground truth, oracle forecast, generation and calibration report, cleaning log |
| `data/processed/` | cleaned and integrated panel, feature table, data dictionary |
| `outputs/tables/` | quality assessment, descriptive statistics, hypothesis tests, tuning trials, selected parameters, model comparison, DM tests, error breakdown, rain-unknown experiment, sensitivity |
| `outputs/figures/` | Chapter 3 method figures and Chapter 4 result figures |
| `outputs/predictions.csv.gz` | every forecast from the backtest |
| `outputs/run_manifest.json` | file hashes, configuration and package versions |
| `models/deployed/bundle.joblib` | best next-day and intraday models trained on all data |

## 4. Deployment

```bash
uvicorn deploy.app:app --port 8000
# open http://localhost:8000
python -m deploy.camera_simulator --days 1 --interval 2      # in a second terminal
```

The service seeds its SQLite store with the cleaned history, accepts readings at
`POST /api/readings` and rainfall at `POST /api/weather`, and serves forecasts at
`GET /api/forecast`. Interactive API documentation is at `http://localhost:8000/docs`.
Set `HTF_API_KEY` to require an `X-API-Key` header on POST requests.

Example reading:

```json
{"readings": [{"timestamp": "2025-07-01 07:00:00", "corridor": "Borrowdale Road",
               "avg_speed_kmh": 24.6, "vehicle_count": 3150}]}
```

## 5. Tests

```bash
python -m pytest -q
```

## 6. Code map (Chapter 3 sections)

| Section | Module |
|---|---|
| 3.4.1 Data sources and acquisition | `htf/data_sources.py`, `htf/generator.py` |
| 3.4.3 Data quality assessment | `htf/quality.py` |
| 3.4.4 Cleaning and preprocessing | `htf/cleaning.py` |
| 3.4.5 Integration and merging | `htf/integration.py` |
| 3.4.6 Feature engineering | `htf/features.py` |
| 3.4.7 Dimensionality reduction | `htf/tuning.py` (permutation importance) |
| 3.4.11 Versioning | `htf/versioning.py` |
| 3.5 Model selection | `htf/models/` |
| 3.6, 3.8 Training, validation and testing | `htf/backtest.py`, `htf/evaluation.py` |
| 3.7 Tuning | `htf/tuning.py` |
| 3.9 Statistical analysis | `htf/eda.py`, `htf/analysis.py` |
| Deployment | `deploy/` |

All assumptions of the generator are in `htf/config.py`.
