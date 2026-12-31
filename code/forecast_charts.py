"""Seven-day forecast charts for each vegetable and the all-item index."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"/"charts"/"forecasts"
OUT.mkdir(parents=True,exist_ok=True)
v=pd.read_csv(ROOT/"outputs/vegetables/forecast_v2/vegetable_7day_forecast.csv")
for name,g in v.groupby("Commodity"):
    g=g.sort_values("Horizon")
    fig,ax=plt.subplots(figsize=(9,5))
    for model in ("XGBoost","GRU","Ensemble"):
        ax.plot(pd.to_datetime(g.ForecastDate),g[model],marker="o",label=model)
    ax.set(title=f"{name} — seven-day forecast",ylabel="NPR/kg",xlabel="Forecast date")
    ax.legend(); ax.grid(alpha=.25); fig.autofmt_xdate(); fig.tight_layout()
    safe="".join(c if c.isalnum() else "_" for c in name)
    fig.savefig(OUT/f"{safe}.png",dpi=160); plt.close(fig)
k=pd.read_csv(ROOT/"outputs/kvpi/kvpi_7day_forecast.csv")
fig,ax=plt.subplots(figsize=(9,5))
for model in ("XGBoost","GRU","Ensemble"):
    ax.plot(pd.to_datetime(k.ForecastDate),k[model],marker="o",label=model)
ax.set(title="All-item index — seven-day forecast",ylabel="Index points")
ax.legend(); ax.grid(alpha=.25); fig.autofmt_xdate(); fig.tight_layout()
fig.savefig(OUT/"kvpi.png",dpi=160); plt.close(fig)
print("Saved forecast charts:",OUT)
