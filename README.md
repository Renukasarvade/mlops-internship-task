# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal, reproducible MLOps-style batch pipeline that computes a rolling mean on OHLCV close prices and generates a binary trading signal.

---

## Project Structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md         # This file
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

### Verify outputs

```bash
cat metrics.json   # structured metrics
cat run.log        # detailed execution log
```

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml` internally
- Writes `metrics.json` and `run.log` inside the container
- Prints the final metrics JSON to **stdout**
- Exits with code **0** on success, **non-zero** on failure

### (Optional) Copy outputs out of the container

```bash
docker run --rm -v $(pwd)/output:/app/out mlops-task \
  python run.py \
  --input data.csv \
  --config config.yaml \
  --output /app/out/metrics.json \
  --log-file /app/out/run.log
```

---

## config.yaml

```yaml
seed: 42
window: 5
version: "v1"
```

| Key     | Type   | Description                          |
|---------|--------|--------------------------------------|
| seed    | int    | NumPy random seed for reproducibility|
| window  | int    | Rolling mean window size             |
| version | string | Pipeline version tag                 |

---

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 51,
  "seed": 42,
  "status": "success"
}
```

> **Note on rows_processed:** With `window=5`, the first 4 rows have insufficient history for a rolling mean and are excluded from signal computation, yielding 9,996 valid rows from 10,000 total. This behaviour is consistent and documented in `run.py`.

### Error output shape

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

---

## Pipeline Steps

1. **Load & validate config** — parses YAML, checks required keys (`seed`, `window`, `version`), sets `numpy.random.seed`
2. **Load & validate dataset** — handles missing file, bad CSV, empty file, missing `close` column, non-numeric values
3. **Rolling mean** — computed with `min_periods=window`; the first `window-1` rows produce NaN and are excluded from downstream steps
4. **Signal generation** — `signal = 1` if `close > rolling_mean`, else `0`
5. **Metrics & timing** — computes `rows_processed`, `signal_rate`, `latency_ms`; writes `metrics.json`; logs all steps to `run.log`

---

## Reproducibility

Results are fully deterministic given the same `config.yaml` and `data.csv`. The seed controls any stochastic elements; the rolling mean and signal logic are pure deterministic transforms.