from sklearn.ensemble import IsolationForest

def train_iforest(X):
    m = IsolationForest(contamination=0.1, random_state=42)
    m.fit(X)
    return m

def score(m,X):
    return -m.decision_function(X)