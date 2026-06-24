from sklearn.linear_model import LogisticRegression

def train(X,y):
    m = LogisticRegression(max_iter=200)
    m.fit(X,y)
    return m