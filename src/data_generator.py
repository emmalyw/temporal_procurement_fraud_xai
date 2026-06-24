import numpy as np
import pandas as pd

def generate(n_vendors=40, n_tx=1500, seed=42):
    np.random.seed(seed)
    vendors = [f"V{i}" for i in range(n_vendors)]
    base_risk = np.random.beta(2,5,size=n_vendors)

    rows = []
    for i in range(n_tx):
        v = np.random.choice(vendors)
        idx = int(v[1:])
        amt = np.random.lognormal(3,1)
        fraud_p = base_risk[idx]*0.6 + (amt>80)*0.2 + np.random.rand()*0.2
        y = 1 if fraud_p > 0.75 else 0
        rows.append([i,v,amt,base_risk[idx],y])

    return pd.DataFrame(rows, columns=["tx_id","vendor","amount","vendor_risk","label"])