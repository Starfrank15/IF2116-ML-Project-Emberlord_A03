from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import SequentialFeatureSelector

def two_stage_leak_free_selection(train_df, y_train, feature_pool, corr_threshold=0.95, tol=1e-3, n_splits=5):
    corr_mat = train_df[feature_pool].corr().abs()
    target_corr = train_df[feature_pool].corrwith(y_train).abs()
    dropped = []
    for i, fi in enumerate(feature_pool):
        if fi in dropped:
            continue
        for fj in feature_pool[i + 1:]:
            if fj in dropped:
                continue
            if corr_mat.loc[fi, fj] > corr_threshold:
                if target_corr[fi] >= target_corr[fj]:
                    dropped.append(fj)
                else:
                    dropped.append(fi)
                    break
    non_collinear = [f for f in feature_pool if f not in dropped]
    X_s = StandardScaler().fit_transform(train_df[non_collinear])
    tscv = TimeSeriesSplit(n_splits=n_splits)
    sfs = SequentialFeatureSelector(
        LinearRegression(), n_features_to_select="auto", tol=tol,
        direction="forward", scoring="neg_root_mean_squared_error", cv=tscv
    ).fit(X_s, y_train)
    selected = [f for f, keep in zip(non_collinear, sfs.get_support()) if keep]
    return selected, dropped
