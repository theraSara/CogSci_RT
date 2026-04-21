import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression


def compute_log_likelihood(y_true, y_pred):
    residuals = y_true - y_pred
    sigma2 = np.var(residuals)
    sigma2 = max(sigma2, 1e-12)
    return -0.5 * np.sum(np.log(2 * np.pi * sigma2) + (residuals ** 2) / sigma2)


def run_cv_with_feature(df, feature_col, random_state=42):
    eval_df = df.dropna(subset=["RT_N1", "word_length", "freq", feature_col]).copy()
    eval_df["log_RT"] = np.log(eval_df["RT_N1"])

    docs = eval_df["doc_id"].unique()
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)

    baseline_lls = []
    full_lls = []
    fold_rows = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(docs), start=1):
        train_docs = docs[train_idx]
        test_docs = docs[test_idx]

        train_df = eval_df[eval_df["doc_id"].isin(train_docs)]
        test_df = eval_df[eval_df["doc_id"].isin(test_docs)]

        y_train = train_df["log_RT"]
        y_test = test_df["log_RT"]

        X_train_base = train_df[["word_length", "freq"]]
        X_test_base = test_df[["word_length", "freq"]]

        base_model = LinearRegression()
        base_model.fit(X_train_base, y_train)
        y_pred_base = base_model.predict(X_test_base)
        ll_base = compute_log_likelihood(y_test.values, y_pred_base)
        baseline_lls.append(ll_base)

        X_train_full = train_df[["word_length", "freq", feature_col]]
        X_test_full = test_df[["word_length", "freq", feature_col]]

        full_model = LinearRegression()
        full_model.fit(X_train_full, y_train)
        y_pred_full = full_model.predict(X_test_full)
        ll_full = compute_log_likelihood(y_test.values, y_pred_full)
        full_lls.append(ll_full)

        fold_rows.append({
            "Fold": fold,
            "Delta_LL": ll_full - ll_base
        })

    return {
        "feature": feature_col,
        "mean_baseline_ll": np.mean(baseline_lls),
        "mean_full_ll": np.mean(full_lls),
        "mean_delta_ll": np.mean(full_lls) - np.mean(baseline_lls),
        "fold_df": fold_rows,
    }