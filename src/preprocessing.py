import pandas as pd

def build_features(df):
    df = df.copy()
    df["amount_log"] = (df["amount"]+1).apply(lambda x: __import__("math").log(x))
    m = df.groupby("vendor")["amount"].mean().to_dict()
    df["vendor_mean"] = df["vendor"].map(m)
    df["ratio"] = df["amount"]/(df["vendor_mean"]+1e-6)
    return df