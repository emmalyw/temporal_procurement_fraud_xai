from sklearn.metrics import roc_auc_score, precision_score, recall_score

def eval(y_true, y_score, y_pred):
    return {
        "auc": roc_auc_score(y_true,y_score),
        "precision": precision_score(y_true,y_pred),
        "recall": recall_score(y_true,y_pred)
    }