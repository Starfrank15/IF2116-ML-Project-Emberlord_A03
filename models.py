from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def build_linear_pipeline():
    return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])

def build_ridge_pipeline(alpha=200.0, random_state=42):
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha, random_state=random_state))])

def build_tuned_random_forest(random_state=42):
    return RandomForestRegressor(
        n_estimators=400, max_depth=10, min_samples_leaf=5,
        max_features=0.6, random_state=random_state, n_jobs=-1
    )

def build_final_gbr_huber(random_state=42):
    return GradientBoostingRegressor(
        loss="huber", alpha=0.85, n_estimators=150, learning_rate=0.05,
        max_depth=3, min_samples_leaf=12, subsample=0.85, random_state=random_state
    )
