import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from src.data_generator import generate
from src.preprocessing import build_features
from src.baseline import train
from src.model import train_iforest, score
from src.evaluation import eval

def main():
    df = generate()
    df = build_features(df)

    X = df[["amount","vendor_risk","ratio"]].values
    y = df["label"].values

    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.3,random_state=42)

    # baseline
    lr = train(Xtr,ytr)
    p1 = lr.predict_proba(Xte)[:,1]
    b_pred = (p1>0.5).astype(int)

    # improved
    iso = train_iforest(Xtr)
    s = score(iso,Xte)
    s = (s - s.min())/(s.max()-s.min()+1e-9)
    i_pred = (s>0.5).astype(int)

    print("Baseline AUC:", roc_auc_score(yte,p1))
    print("Improved AUC:", roc_auc_score(yte,s))
    print("Baseline:", eval(yte,p1,b_pred))
    print("Improved:", eval(yte,s,i_pred))

if __name__=="__main__":
    main()