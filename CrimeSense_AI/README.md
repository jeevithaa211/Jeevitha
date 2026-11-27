# CrimeSense AI: Monthly Crime Analysis and Forecasting

This project analyzes monthly recorded crime incidents in Bengaluru and demonstrates a Prophet-based monthly forecasting baseline.

## Project files
- `src/crime_forecasting.py` — preprocessing, chronological holdout evaluation, full-data forecast, and plot/CSV generation.
- `requirements.txt` — Python dependencies.
- `data/` — place `bangalore_crime_dataset.csv` here before running.

The dataset and ready-to-upload package are available in the ChatGPT conversation's ZIP attachment. The dataset is not committed in this repository folder yet.

## Dataset expectations
The CSV should include a `date` column. The supplied dataset has incident-level rows; the script aggregates them into monthly counts.

## Setup and run
Use Python 3.10 or newer.

```bash
pip install -r requirements.txt
python src/crime_forecasting.py
```

The script expects `data/bangalore_crime_dataset.csv` and writes results to `outputs/`.

## Outputs
- Monthly incident-count CSV
- Chronological test predictions
- MAE, MSE, RMSE, and R² printed to the console
- Monthly history, actual-vs-predicted, and forecast plots
- Monthly forecast for 2027

## Important limitations
There are only 24 monthly observations (January 2023–December 2024) in the supplied data. A short holdout and long-range forecast are uncertain. Results describe recorded dataset entries, not verified future crime, and should not be used for operational policing or decisions about individuals or neighborhoods.
