import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def chronological_split(df, train_ratio=0.70, val_ratio=0.85):
    n = len(df)
    tr_end = int(n * train_ratio)
    va_end = int(n * val_ratio)
    return df.iloc[:tr_end].copy(), df.iloc[tr_end:va_end].copy(), df.iloc[va_end:].copy()

def evaluate_regression(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }
