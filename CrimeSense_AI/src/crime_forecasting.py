from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bangalore_crime_dataset.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    if "date" not in df.columns:
        raise ValueError("Dataset must contain a 'date' column.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    monthly = (df.set_index("date").resample("MS").size()
                 .rename("y").reset_index().rename(columns={"date": "ds"}))
    months = pd.date_range(monthly.ds.min(), monthly.ds.max(), freq="MS")
    monthly = (monthly.set_index("ds").reindex(months, fill_value=0)
                      .rename_axis("ds").reset_index())
    monthly.to_csv(OUT / "monthly_crime_counts.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly.ds, monthly.y, marker="o")
    ax.set(title="Monthly Recorded Crime Incidents - Bengaluru Dataset",
           xlabel="Month", ylabel="Number of records")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "monthly_history.png", dpi=160)
    plt.close(fig)

    # Chronological holdout: last 20% of months, with at least 3 test months.
    n_test = max(3, round(len(monthly) * .20))
    train, test = monthly.iloc[:-n_test], monthly.iloc[-n_test:]
    model = Prophet(yearly_seasonality=len(train) >= 24,
                    weekly_seasonality=False, daily_seasonality=False)
    model.fit(train)
    forecast = model.predict(test[["ds"]])
    evaluated = test.merge(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]], on="ds")
    evaluated.to_csv(OUT / "test_predictions.csv", index=False)
    mae = mean_absolute_error(evaluated.y, evaluated.yhat)
    mse = mean_squared_error(evaluated.y, evaluated.yhat)
    rmse = np.sqrt(mse)
    r2 = r2_score(evaluated.y, evaluated.yhat) if len(evaluated) > 1 else float("nan")
    print(f"MAE={mae:.3f} | MSE={mse:.3f} | RMSE={rmse:.3f} | R2={r2:.3f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(evaluated.ds, evaluated.y, marker="o", label="Actual")
    ax.plot(evaluated.ds, evaluated.yhat, marker="o", label="Prophet prediction")
    ax.set(title="Actual vs Predicted Monthly Crime Records",
           xlabel="Month", ylabel="Number of records")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    final_model = Prophet(yearly_seasonality=len(monthly) >= 24,
                          weekly_seasonality=False, daily_seasonality=False)
    final_model.fit(monthly)
    future = final_model.make_future_dataframe(periods=36, freq="MS")
    full_forecast = final_model.predict(future)
    out = full_forecast.loc[full_forecast.ds.dt.year == 2027,
                            ["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    out.columns = ["Month", "Predicted_Crime_Records", "Lower_Estimate", "Upper_Estimate"]
    out.to_csv(OUT / "crime_forecast_2027.csv", index=False)
    fig = final_model.plot(full_forecast)
    fig.tight_layout()
    fig.savefig(OUT / "forecast_plot.png", dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
