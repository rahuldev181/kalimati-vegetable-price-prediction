"""Causal pooled vegetable forecasting with walk-forward model selection."""
from pathlib import Path
from datetime import datetime, timezone
import sys, json
import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "kvpi"))
import train_all_item_index as engine

DATA = ROOT / "data"
OUT = ROOT / "outputs" / "vegetables" / "forecast_v2"
MODELS = ROOT / "models" / "vegetables" / "forecast_v2"
CROPS = ["Cauli Local", "Cabbage(Local)", "Potato Red(Long)", "Carrot(Local)", "Tomato Small(Local)"]

def context():
    fuel = pd.read_csv(DATA / "Nepal_Fuel_Prices_Merged.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    fuel = fuel.select_dtypes(include="number").groupby(level=0).mean().add_prefix("fuel_")
    fest = pd.read_csv(DATA / "Nepal_Calendar_Festivals_2070-2083.csv", parse_dates=["Date"])
    festival = fest.assign(festival=fest["Is Festival"].astype(str).str.lower().eq("yes").astype(int)).groupby("Date").festival.max()
    return fuel, festival

def prepare():
    raw = pd.read_csv(DATA / "kalimati_2014_today_English_cleaned.csv")
    raw["Date"] = pd.to_datetime(raw.Date, errors="coerce")
    raw["Commodity"] = raw.Commodity.astype(str).str.strip()
    raw["Price"] = pd.to_numeric(raw.AvgPrice.astype(str).str.replace("Rs","",regex=False)
        .str.replace(",","",regex=False).str.strip(),errors="coerce")
    raw = raw[raw.Unit.astype(str).str.strip().str.upper().eq("KG") & raw.Price.gt(0) & raw.Date.notna()]
    prices = raw.pivot_table(index="Date",columns="Commodity",values="Price",aggfunc="mean").sort_index()
    fuel, fest = context()
    frames, ys, xs, dates, bases, crop_ids = [], [], [], [], [], []
    for crop_id, crop in enumerate(CROPS):
        if crop not in prices: raise ValueError(f"Missing crop: {crop}")
        observed = prices[crop].asfreq("D")
        filled = observed.ffill(limit=7)
        f, _, x, origin = engine.make_samples(filled)
        target = pd.DataFrame({h:np.log(observed.shift(-h)/filled) for h in range(1,8)}).loc[origin].to_numpy()
        f = f.copy()
        f["crop_id"] = crop_id
        # Lag fuel by one day to avoid assuming same-day publication.
        prior = origin - pd.Timedelta(days=1)
        for col in fuel:
            f[col] = fuel[col].reindex(fuel.index.union(prior)).sort_index().ffill().reindex(prior).to_numpy()
        f["festival"] = fest.reindex(origin).fillna(0).to_numpy()
        f = f.replace([np.inf,-np.inf],np.nan)
        frames.append(f.reset_index(drop=True)); ys.append(target); xs.append(x)
        dates.extend(origin); bases.extend(filled.loc[origin].to_numpy()); crop_ids.extend([crop_id]*len(origin))
    return (pd.concat(frames,ignore_index=True),np.concatenate(ys),np.concatenate(xs),
            pd.DatetimeIndex(dates),np.asarray(bases),np.asarray(crop_ids),prices.index.max())

def fit():
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    f,y,x,dates,base,crop,last_date = prepare()
    end = dates + pd.Timedelta(days=7)
    complete = np.isfinite(y).all(axis=1)
    cv, oof, epochs = [], [], []
    for year in engine.FOLDS:
        tr = np.asarray(end < pd.Timestamp(f"{year}-01-01")) & complete
        va = np.asarray((dates >= pd.Timestamp(f"{year}-01-01")) & (end <= pd.Timestamp(f"{year}-12-31"))) & complete
        predictions = {}
        for depth in (2,4):
            models = engine.fit_xgb(f,y,tr,depth)
            predictions[f"xgb_depth_{depth}"] = engine.xgb_predict(models,f.iloc[va])
        gru = engine.fit_gru(x,y,tr,va)
        epochs.append(gru[3])
        predictions["gru"] = engine.gru_predict(gru,x[va])
        for name,p in predictions.items():
            for h in range(7):
                cv.append({"fold":year,"model":name,"horizon":h+1,
                    "mae":float(np.mean(base[va]*abs(np.exp(p[:,h])-np.exp(y[va,h]))))})
        oof.append((y[va],predictions,base[va]))
        print("Vegetable CV completed",year,flush=True)
    cv = pd.DataFrame(cv)
    cv.to_csv(OUT / "train_cv_scores.csv",index=False)
    depth = min((2,4),key=lambda d:cv.loc[cv.model.eq(f"xgb_depth_{d}"),"mae"].mean())
    truth = np.concatenate([a for a,_,_ in oof])
    current = np.concatenate([b for _,_,b in oof])
    px = np.concatenate([p[f"xgb_depth_{depth}"] for _,p,_ in oof])
    pg = np.concatenate([p["gru"] for _,p,_ in oof])
    weights = np.array([min(np.linspace(0,1,21),key=lambda w:
        np.mean(current*abs(np.exp(w*px[:,h]+(1-w)*pg[:,h])-np.exp(truth[:,h])))) for h in range(7)])
    tr = np.asarray(end <= pd.Timestamp("2023-12-31")) & complete
    models = engine.fit_xgb(f,y,tr,depth)
    gru = engine.fit_gru(x,y,tr,epochs=int(np.median(epochs)))
    joblib.dump({"models":models,"features":list(f.columns),"weights":weights},MODELS / "xgboost.joblib")
    net, mean, std, ep = gru
    torch.save({"state_dict":net.state_dict(),"mean":mean,"std":std},MODELS / "gru.pt")
    metrics = []
    for split,mask in [
        ("validation",np.asarray((dates >= pd.Timestamp("2024-01-01")) & (end <= pd.Timestamp("2024-12-31"))) & complete),
        ("test",np.asarray(dates >= pd.Timestamp("2025-01-01")) & complete)]:
        a = engine.xgb_predict(models,f.iloc[mask])
        b = engine.gru_predict(gru,x[mask])
        for name,p in (("XGBoost",a),("GRU",b),("Ensemble",weights*a+(1-weights)*b)):
            for crop_id,c in enumerate(CROPS):
                subset = crop[mask] == crop_id
                for h in range(7):
                    if not subset.any(): continue
                    err = base[mask][subset]*abs(np.exp(p[subset,h])-np.exp(y[mask][subset,h]))
                    metrics.append({"split":split,"model":name,"commodity":c,"horizon":h+1,
                        "mae":float(err.mean()),"rows":int(subset.sum())})
    pd.DataFrame(metrics).to_csv(OUT / "model_metrics.csv",index=False)
    (OUT / "training_run.json").write_text(json.dumps({"completed_utc":datetime.now(timezone.utc).isoformat(),
        "cv_years":list(engine.FOLDS),"selected_depth":depth,"gru_epochs":ep,
        "xgb_weights":weights.tolist(),"last_data_date":str(last_date.date()),
        "target":"log price change","features":list(f.columns)},indent=2),encoding="utf-8")
    forecast()

def forecast():
    torch.set_num_threads(2)
    f,_,x,dates,base,crop,last_date = prepare()
    bundle = joblib.load(MODELS / "xgboost.joblib")
    state = torch.load(MODELS / "gru.pt",map_location="cpu",weights_only=True)
    net = engine.IndexGRU()
    net.load_state_dict(state["state_dict"]); net.eval()
    gru = (net,state["mean"],state["std"],0)
    if list(f.columns) != bundle["features"]: raise ValueError("Feature schema changed")
    rows = []
    for crop_id,c in enumerate(CROPS):
        ids = np.flatnonzero(crop == crop_id)
        if not len(ids): raise ValueError(f"No usable history for {c}")
        i = ids[-1]
        age = (last_date-dates[i]).days
        a = engine.xgb_predict(bundle["models"],f.iloc[[i]])[0]
        b = engine.gru_predict(gru,x[i:i+1])[0]
        w = bundle["weights"]
        for h in range(7):
            rows.append({"Commodity":c,"Unit":"KG","OriginDate":str(dates[i].date()),
                "ForecastDate":str((dates[i]+pd.Timedelta(days=h+1)).date()),"Horizon":h+1,
                "DaysStale":age,"XGBoost":base[i]*np.exp(a[h]),"GRU":base[i]*np.exp(b[h]),
                "Ensemble":base[i]*np.exp(w[h]*a[h]+(1-w[h])*b[h])})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT / "vegetable_7day_forecast.csv",index=False)
    out.to_excel(OUT / "vegetable_7day_forecast.xlsx",index=False)
    print("Forecast saved:",OUT,flush=True)

if __name__ == "__main__":
    fit()
