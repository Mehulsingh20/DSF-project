# Delhi Air Forecast

Forecast Delhi's AQI for the next 24 hours from hourly OpenAQ observations. The model predicts a 24-hour mean for PM₂.₅, PM₁₀ and NO₂, applies CPCB sub-index breakpoints, and reports the highest sub-index. The dashboard shows the forecast window, the pollutants behind the score, and held-out performance against a 24-hour persistence baseline.

## Run the dashboard

From the repository root, create a Python 3.12 virtual environment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
```

Start FastAPI and Streamlit in separate terminals.

```sh
.venv/bin/python -m uvicorn delhi_aqi.app.api:app --host 127.0.0.1 --port 8000
```

```sh
.venv/bin/python -m streamlit run delhi_aqi/app/dashboard.py
```

Open the dashboard at http://localhost:8501 or the interactive API docs at http://localhost:8000/docs. Set `AQI_API_URL` if Streamlit should use a different backend address. Set `AQI_DATA_DIR` if the backend should load the continuous CSV, AQI model, and evaluation CSV from a single override directory.

## Project layout

| Location | Contents |
| --- | --- |
| `delhi_aqi/app/` | FastAPI endpoints and Streamlit dashboard |
| `delhi_aqi/data/` | OpenAQ extraction, station aggregation, cleaning, and gap filling |
| `delhi_aqi/modeling/` | Shared forecasting features, AQI calculation, and training |
| `data/raw/` | Original hourly sensor CSVs |
| `data/processed/` | Hourly aggregates, cleaned data, and model inputs |
| `artifacts/models/` | Trained models and fitted scalers |
| `artifacts/evaluation/` | Held-out AQI predictions |

## Rebuild the data and models

The repository includes the datasets and model needed to run the app. To regenerate the AQI model from the included sensor files, run these commands from the repository root.

```sh
.venv/bin/python -m delhi_aqi.data.aggregate
.venv/bin/python -m delhi_aqi.data.clean
.venv/bin/python -m delhi_aqi.data.fill
.venv/bin/python -m delhi_aqi.modeling.train_aqi
```

Run `.venv/bin/python -m delhi_aqi.modeling.train_aqi --predict` for a forecast from the latest stored observation. Run `.venv/bin/python -m delhi_aqi.modeling.train_pm25` to train the separate hourly PM₂.₅ forecast. Use `--help` on each command to see its path overrides.

To fetch OpenAQ measurements, supply `OPENAQ_API_KEY` through your shell environment and run `.venv/bin/python -u -m delhi_aqi.data.extract`. Extraction skips files already present, so use `--output` with a new directory to download a fresh snapshot, then pass that directory to aggregation with `--source`.

## Refresh OpenAQ at server startup

Set `OPENAQ_API_KEY` in the environment that starts FastAPI, then start it using the command above. The key stays in the backend process. FastAPI starts a background refresh and can serve the last saved forecast while the refresh runs. If the key is missing or OpenAQ fails, check the server log for the refresh status.

The refresh fetches completed hours for sensors already in the raw history, starting two days before the last published hour to catch late readings. It merges readings by sensor and timestamp and reruns aggregation, coverage filtering, and gap filling. The app publishes an updated rolling 24-hour forecast once there is a newer hour with at least five contributing stations for each AQI pollutant. The dashboard labels the forecast window using the newest hour that meets this rule.

Set `AQI_RAW_DIR` to use a different sensor-history directory. If `AQI_DATA_DIR` is set, the refresh reads the model and continuous CSV from that directory and writes updated CSVs there. To catch up manually without restarting the server, use the same environment and run:

```sh
.venv/bin/python -u -m delhi_aqi.data.refresh
```
