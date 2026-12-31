"""Regenerate preprocessing, evaluation and forecast visualizations."""
from pathlib import Path
import subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs"/"charts"
V=ROOT/"outputs"/"vegetables"/"forecast_v2"
K=ROOT/"outputs"/"kvpi"
def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)
def main():
    pre=OUT/"preprocessing"
    raw=pd.read_csv(ROOT/"data/kalimati_2014_today_English_cleaned.csv",parse_dates=["Date"])
    crops=["Cauli Local","Cabbage(Local)","Potato Red(Long)","Carrot(Local)","Tomato Small(Local)"]
    raw=raw[raw.Unit.astype(str).str.strip().str.upper().eq("KG") & raw.Commodity.isin(crops)].copy()
    raw["price"]=pd.to_numeric(raw.AvgPrice.astype(str).str.replace("Rs","",regex=False).str.replace(",","",regex=False).str.strip(),errors="coerce")
    raw=raw[raw.price.gt(0)]
    daily=raw.pivot_table(index="Date",columns="Commodity",values="price").sort_index().asfreq("D")
    fig,ax=plt.subplots(figsize=(13,6))
    daily.rolling(30,min_periods=7).mean().plot(ax=ax)
    ax.set(title="Vegetable prices — 30-day rolling mean",ylabel="NPR/kg")
    save(fig,pre/"vegetable_price_history.png")
    fig,ax=plt.subplots(figsize=(9,5))
    daily.notna().mean().mul(100).plot.bar(ax=ax)
    ax.set(title="Observed price coverage",ylabel="% of calendar days")
    save(fig,pre/"vegetable_coverage.png")
    idx=pd.read_csv(K/"kvpi_all_items_daily.csv",parse_dates=["Date"])
    fig,ax=plt.subplots(figsize=(12,5))
    ax.plot(idx.Date,idx["index"],lw=.8)
    ax.set(title="All-item index — 2014 mean = 100",ylabel="Index points")
    save(fig,pre/"index_history.png")
    fig,ax=plt.subplots(figsize=(12,4))
    ax.plot(idx.Date,100*idx.coverage,lw=.8)
    ax.set(title="Index item availability",ylabel="Coverage %",ylim=(0,100))
    save(fig,pre/"index_coverage.png")
    for label,folder,file in (("vegetables",V,"model_metrics.csv"),("kvpi",K,"kvpi_model_metrics.csv")):
        d=pd.read_csv(folder/file)
        for split,g in d.groupby("split"):
            t=g.groupby(["horizon","model"]).mae.mean().unstack()
            ax=t.plot(marker="o",title=f"{label} — {split} MAE")
            ax.set_ylabel("MAE")
            save(ax.figure,OUT/"evaluation"/f"{label}_{split}_mae.png")
        cv=pd.read_csv(folder/"train_cv_scores.csv")
        t=cv.groupby(["fold","model"]).mae.mean().unstack()
        ax=t.plot(marker="o",title=f"{label} — walk-forward CV")
        ax.set_ylabel("MAE")
        save(ax.figure,OUT/"evaluation"/f"{label}_cv.png")
    v=pd.read_csv(V/"model_metrics.csv")
    for crop,g in v[v.split.eq("test")].groupby("commodity"):
        ax=g.pivot_table(index="horizon",columns="model",values="mae").plot(marker="o",title=f"{crop} — test MAE")
        ax.set_ylabel("NPR/kg")
        safe="".join(c if c.isalnum() else "_" for c in crop)
        save(ax.figure,OUT/"evaluation"/f"{safe}.png")
    subprocess.run([sys.executable,"-B",str(ROOT/"code/forecast_charts.py")],check=True)
    print("Updated charts in",OUT)
if __name__=="__main__":
    main()
