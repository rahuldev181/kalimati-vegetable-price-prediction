"""Export causal features and observed targets used by vegetable training."""
from vegetable_pipeline import prepare, OUT, CROPS
import pandas as pd

def main():
    f,y,_,dates,_,crop,_ = prepare()
    panel = f.copy()
    panel.insert(0,"OriginDate",dates)
    panel.insert(1,"Commodity",[CROPS[i] for i in crop])
    for h in range(7):
        panel[f"target_log_change_h{h+1}"] = y[:,h]
    OUT.mkdir(parents=True,exist_ok=True)
    panel.to_csv(OUT/"feature_panel.csv",index=False)
    print("Saved",OUT/"feature_panel.csv")
if __name__ == "__main__":
    main()
