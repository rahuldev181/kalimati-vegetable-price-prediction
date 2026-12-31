"""All-item chain-linked price index and seven-day walk-forward forecasts."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "kalimati_2014_today_English_cleaned.csv"
OUT = ROOT / "outputs" / "kvpi"
MODELS = ROOT / "models" / "kvpi"
LOOKBACK, HORIZON = 30, 7
FOLDS = (2021, 2022, 2023)

class IndexGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.head = nn.Linear(32, HORIZON)
    def forward(self, x):
        return self.head(self.gru(x)[0][:, -1])

def build_index():
    d = pd.read_csv(DATA)
    d["Date"] = pd.to_datetime(d.Date, errors="coerce")
    d["Commodity"] = d.Commodity.astype("string").str.strip()
    listed = set(d.Commodity.dropna())
    d["Unit"] = d.Unit.astype("string").str.strip().str.upper().replace({
        "DOZ":"DOZEN", "PER DOZEN":"DOZEN", "1 PC":"PIECE", "PER PIECE":"PIECE"})
    d["Price"] = pd.to_numeric(d.AvgPrice.astype(str).str.replace("Rs","",regex=False)
        .str.replace(",","",regex=False).str.strip(), errors="coerce")
    d = d.dropna(subset=["Date","Commodity","Unit","Price"])
    d = d[(d.Price > 0) & np.isfinite(d.Price) & d.Commodity.ne("") & d.Unit.ne("")]
    included = set(d.Commodity)
    audit = {"listed_items":len(listed), "included_items":len(included),
             "items_without_valid_quotes":sorted(listed-included)}
    (OUT / "basket_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if listed-included:
        raise ValueError(f"Items without valid quotes: {sorted(listed-included)}")
    wide = d.pivot_table(index="Date", columns=["Commodity","Unit"], values="Price", aggfunc="mean")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))
    base = wide.loc["2014-01-01":"2014-12-31"].mean().to_numpy(dtype=float, copy=True)
    method = np.where(np.isfinite(base), "2014_mean", "linked_at_entry").astype(object)
    available = wide.ffill(limit=7).to_numpy(dtype=float)
    codes, names = pd.factorize(wide.columns.get_level_values(0))
    values, counts = [], []
    prev = 100.0
    for row in available:
        new = np.isfinite(row) & ~np.isfinite(base)
        # Link a new item to the previous index level on its first available quote.
        base[new] = row[new] / (prev / 100.0)
        valid = np.isfinite(row) & np.isfinite(base) & (base > 0)
        if not valid.any():
            values.append(np.nan); counts.append(0); continue
        sums = np.bincount(codes[valid], weights=100.0*row[valid]/base[valid], minlength=len(names))
        n = np.bincount(codes[valid], minlength=len(names))
        level = float(np.mean(sums[n > 0]/n[n > 0]))
        values.append(level); counts.append(int((n > 0).sum()))
        prev = level
    index = pd.DataFrame({"Date":wide.index, "index":values,
        "items_available":counts, "items_total":len(names)})
    # Set the mean of the base calendar year to exactly 100.
    base_year_mean = index.loc[index.Date.dt.year.eq(2014), "index"].mean()
    if not np.isfinite(base_year_mean) or base_year_mean <= 0:
        raise ValueError("No valid 2014 base-year index")
    scale = 100.0 / base_year_mean
    index["index"] *= scale
    index["coverage"] = index.items_available / len(names)
    index.to_csv(OUT / "kvpi_all_items_daily.csv", index=False)
    basket = pd.DataFrame({"base_price":base/scale, "base_method":method,
        "quote_count":wide.notna().sum().to_numpy(),
        "first_date":wide.apply(lambda col: col.first_valid_index()).to_numpy()})
    basket.index = wide.columns
    basket.index.names = ["Commodity","Unit"]
    basket.reset_index().to_csv(OUT / "kvpi_all_items_basket.csv", index=False)
    return index.set_index("Date")["index"], audit

def features(s):
    log = np.log(s)
    f = pd.DataFrame({f"lag_{k}":log.shift(k)-log for k in (1,2,3,7,14,21,28,30,365)})
    for w in (7,14,30):
        f[f"mean_{w}"] = log.rolling(w).mean()-log
        f[f"std_{w}"] = log.rolling(w).std()
    f["weekday"] = f.index.day_of_week
    f["year_sin"] = np.sin(2*np.pi*f.index.day_of_year/365.25)
    f["year_cos"] = np.cos(2*np.pi*f.index.day_of_year/365.25)
    return f

def make_samples(s):
    f = features(s)
    y = pd.DataFrame({h:np.log(s.shift(-h)/s) for h in range(1,HORIZON+1)})
    dates, seq = [], []
    for i in range(LOOKBACK-1,len(s)):
        x = np.log(s.iloc[i-LOOKBACK+1:i+1].to_numpy(dtype=np.float32)/float(s.iloc[i]))
        if np.isfinite(x).all():
            dates.append(s.index[i]); seq.append(x)
    dates = pd.DatetimeIndex(dates)
    valid = f.loc[dates].notna().all(axis=1).to_numpy()
    return f.loc[dates[valid]], y.loc[dates[valid]].to_numpy(), np.array(seq)[valid], dates[valid]

def fit_gru(x, y, train, valid=None, epochs=20):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    mean, std = float(x[train].mean()), float(x[train].std()) or 1.0
    xt = torch.tensor(((x-mean)/std)[:,:,None], dtype=torch.float32)
    yt = torch.tensor((y-mean)/std, dtype=torch.float32)
    net = IndexGRU()
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    best, state, best_epoch, wait = float("inf"), None, epochs, 0
    ids = np.flatnonzero(train)
    for epoch in range(1,epochs+1):
        net.train()
        for batch in np.array_split(rng.permutation(ids), max(1,int(np.ceil(len(ids)/64)))):
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(xt[batch]),yt[batch])
            loss.backward(); opt.step()
        if valid is not None:
            net.eval()
            with torch.no_grad():
                score = float(nn.functional.mse_loss(net(xt[valid]),yt[valid]))
            if score < best:
                best, best_epoch, wait = score, epoch, 0
                state = {k:v.clone() for k,v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 4: break
    if state is not None: net.load_state_dict(state)
    net.eval()
    return net, mean, std, best_epoch

def gru_predict(bundle, x):
    net, mean, std, _ = bundle
    with torch.no_grad():
        return net(torch.tensor(((x-mean)/std)[:,:,None],dtype=torch.float32)).numpy()*std+mean

def fit_xgb(f, y, train, depth, rounds=250):
    models = []
    for h in range(HORIZON):
        model = XGBRegressor(n_estimators=rounds, max_depth=depth, learning_rate=.03,
            subsample=.8, colsample_bytree=.8, objective="reg:squarederror",
            n_jobs=4, random_state=42)
        model.fit(f.iloc[train],y[train,h])
        models.append(model)
    return models

def xgb_predict(models, f):
    return np.column_stack([m.predict(f) for m in models])

def run():
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    s, audit = build_index()
    f, y, x, dates = make_samples(s)
    base = s.loc[dates].to_numpy()
    end = dates + pd.Timedelta(days=HORIZON)
    cv_rows, oof, epochs = [], [], []
    for year in FOLDS:
        tr = np.asarray(end < pd.Timestamp(f"{year}-01-01")) & np.isfinite(y).all(axis=1)
        va = np.asarray((dates >= pd.Timestamp(f"{year}-01-01")) & (end <= pd.Timestamp(f"{year}-12-31"))) & np.isfinite(y).all(axis=1)
        if not tr.any() or not va.any(): raise ValueError("Empty CV fold")
        predictions = {}
        for depth in (2,4):
            fitted = fit_xgb(f,y,tr,depth)
            predictions[f"xgb_depth_{depth}"] = xgb_predict(fitted,f.iloc[va])
        bundle = fit_gru(x,y,tr,va)
        epochs.append(bundle[3])
        predictions["gru"] = gru_predict(bundle,x[va])
        for name, pred in predictions.items():
            for h in range(HORIZON):
                cv_rows.append({"fold":year,"model":name,"horizon":h+1,
                    "mae":float(np.mean(base[va]*abs(np.exp(pred[:,h])-np.exp(y[va,h]))))})
        oof.append((y[va],predictions,base[va]))
        print("Completed CV fold",year,flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(OUT / "train_cv_scores.csv",index=False)
    depth = min((2,4),key=lambda d:cv.loc[cv.model.eq(f"xgb_depth_{d}"),"mae"].mean())
    truth = np.concatenate([a for a,_,_ in oof])
    oof_base = np.concatenate([b for _,_,b in oof])
    px = np.concatenate([p[f"xgb_depth_{depth}"] for _,p,_ in oof])
    pg = np.concatenate([p["gru"] for _,p,_ in oof])
    weights = []
    for h in range(HORIZON):
        weights.append(float(min(np.linspace(0,1,21),
            key=lambda w:np.mean(oof_base*abs(np.exp(w*px[:,h]+(1-w)*pg[:,h])-np.exp(truth[:,h]))))))
    weights = np.array(weights)
    train = np.asarray(end <= pd.Timestamp("2023-12-31")) & np.isfinite(y).all(axis=1)
    valid = np.asarray((dates >= pd.Timestamp("2024-01-01")) & (end <= pd.Timestamp("2024-12-31"))) & np.isfinite(y).all(axis=1)
    test = np.asarray(dates >= pd.Timestamp("2025-01-01")) & np.isfinite(y).all(axis=1)
    final_xgb = fit_xgb(f,y,train,depth)
    final_gru = fit_gru(x,y,train,epochs=int(np.median(epochs)))
    joblib.dump({"models":final_xgb,"features":list(f.columns)},MODELS / "xgboost.joblib")
    net, mean, std, ep = final_gru
    torch.save({"state_dict":net.state_dict(),"mean":mean,"std":std,
        "lookback":LOOKBACK,"epochs":ep},MODELS / "gru.pt")
    rows = []
    for split,mask in (("validation",valid),("test",test)):
        a = xgb_predict(final_xgb,f.iloc[mask])
        b = gru_predict(final_gru,x[mask])
        for name,p in (("XGBoost",a),("GRU",b),("Ensemble",weights*a+(1-weights)*b)):
            for h in range(HORIZON):
                rows.append({"split":split,"model":name,"horizon":h+1,
                    "mae":float(np.mean(base[mask]*abs(np.exp(p[:,h])-np.exp(y[mask,h])))),"rows":int(mask.sum())})
    pd.DataFrame(rows).to_csv(OUT / "kvpi_model_metrics.csv",index=False)
    last_f = features(s).iloc[[-1]]
    if last_f.isna().any().any(): raise ValueError("Latest features unavailable")
    a = xgb_predict(final_xgb,last_f)[0]
    last_seq = np.log(s.iloc[-LOOKBACK:].to_numpy(dtype=np.float32)/float(s.iloc[-1]))[None,:]
    b = gru_predict(final_gru,last_seq)[0]
    origin = float(s.iloc[-1])
    xgb_levels, gru_levels = origin*np.exp(a), origin*np.exp(b)
    ensemble_levels = origin*np.exp(weights*a+(1-weights)*b)
    forecast = pd.DataFrame({"ForecastDate":[s.index[-1]+pd.Timedelta(days=h) for h in range(1,8)],
        "Horizon":range(1,8),"XGBoost":xgb_levels,"GRU":gru_levels,"Ensemble":ensemble_levels})
    forecast.to_csv(OUT / "kvpi_7day_forecast.csv",index=False)
    forecast.to_excel(OUT / "kvpi_7day_forecast.xlsx",index=False)
    record = {"completed_utc":datetime.now(timezone.utc).isoformat(),
        "source_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(), "basket":audit,
        "index_method":"2014 fixed-base price relatives, linked entrants, rebased to 2014 mean 100",
        "target":"log index change from forecast origin","carry_forward_days":7,"cv_years":list(FOLDS),"selected_xgb_depth":depth,
        "gru_epochs":ep,"xgb_weights_by_horizon":weights.tolist(),
        "index_last_date":str(s.index[-1].date()),"test_start":"2025-01-01"}
    (OUT / "training_run.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(forecast.to_string(index=False))
    print("Training completed",record["completed_utc"],flush=True)

if __name__ == "__main__":
    run()

