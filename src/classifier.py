"""
Walk-forward regime classification.

Three classifiers (Logistic Regression, Random Forest, XGBoost) are trained
and evaluated using an expanding-window walk-forward scheme.  No random
splits — the test set is always strictly in the future of the training set.

The pipeline is run twice per pair: once with DC features, once with
fixed-interval features.  Results are stored for the Diebold-Mariano test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, log_loss
import xgboost as xgb


ModelName = Literal["logistic", "random_forest", "xgboost"]

MODELS: dict[str, object] = {
    "logistic": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "xgboost": xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    ),
}


@dataclass
class FoldResult:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    model_name: str
    feature_set: str              # 'dc' or 'fixed'
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray            # shape (n, n_classes)
    accuracy: float
    f1_macro: float
    log_loss_val: float


@dataclass
class WalkForwardResults:
    pair: str
    theta: float
    folds: list[FoldResult] = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        rows = [
            {
                "fold": r.fold,
                "model": r.model_name,
                "feature_set": r.feature_set,
                "test_start": r.test_start,
                "accuracy": r.accuracy,
                "f1_macro": r.f1_macro,
                "log_loss": r.log_loss_val,
            }
            for r in self.folds
        ]
        return pd.DataFrame(rows)


def walk_forward_cv(
    feature_matrix: pd.DataFrame,
    label_col: str = "regime",
    dc_cols: list[str] | None = None,
    fixed_cols: list[str] | None = None,
    train_months: int = 6,
    test_months: int = 1,
    models: list[ModelName] | None = None,
    pair: str = "EURUSD",
    theta: float = 0.001,
) -> WalkForwardResults:
    """
    Run walk-forward cross-validation for both feature sets and all models.

    Parameters
    ----------
    feature_matrix : DataFrame with DC features, fixed features, and regime labels.
    label_col : column name for the target.
    dc_cols : DC feature column names (auto-detected if None).
    fixed_cols : Fixed-interval feature column names (auto-detected if None).
    train_months : expanding window minimum training length (months).
    test_months : test window step size (months).
    """
    if models is None:
        models = list(MODELS.keys())

    if dc_cols is None:
        dc_cols = [c for c in feature_matrix.columns if c.startswith("dc_")]
    if fixed_cols is None:
        fixed_cols = [c for c in feature_matrix.columns if c.startswith("fx_")]

    # Drop rows with any NaN in labels or any feature set
    all_cols = dc_cols + fixed_cols + [label_col]
    df = feature_matrix[all_cols].dropna()

    results = WalkForwardResults(pair=pair, theta=theta)

    # Generate walk-forward date splits
    splits = _generate_splits(df.index, train_months, test_months)

    for fold_idx, (train_end, test_start, test_end) in enumerate(splits):
        train_mask = df.index <= train_end
        test_mask = (df.index > test_start) & (df.index <= test_end)

        if train_mask.sum() < 100 or test_mask.sum() < 10:
            continue

        y_train = df.loc[train_mask, label_col].to_numpy(dtype=int)
        y_test = df.loc[test_mask, label_col].to_numpy(dtype=int)

        for feat_name, feat_cols in [("dc", dc_cols), ("fixed", fixed_cols)]:
            X_train = df.loc[train_mask, feat_cols].to_numpy(dtype=float)
            X_test = df.loc[test_mask, feat_cols].to_numpy(dtype=float)

            for model_name in models:
                fold_result = _fit_and_evaluate(
                    X_train, y_train, X_test, y_test,
                    model_name=model_name,
                    feature_set=feat_name,
                    fold=fold_idx,
                    train_start=df.index[train_mask][0],
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                )
                results.folds.append(fold_result)

    return results


def _fit_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    feature_set: str,
    fold: int,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> FoldResult:
    clf = MODELS[model_name]

    if model_name == "logistic":
        pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    else:
        pipeline = Pipeline([("clf", clf)])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)

    return FoldResult(
        fold=fold,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        model_name=model_name,
        feature_set=feature_set,
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        accuracy=accuracy_score(y_test, y_pred),
        f1_macro=f1_score(y_test, y_pred, average="macro", zero_division=0),
        log_loss_val=log_loss(y_test, y_prob, labels=[0, 1, 2]),
    )


def _generate_splits(
    index: pd.DatetimeIndex,
    train_months: int,
    test_months: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Yield (train_end, test_start, test_end) tuples for an expanding window.
    train_end == test_start (no gap), expanding by test_months each step.
    """
    start = index.min()
    end = index.max()

    splits = []
    train_end = start + pd.DateOffset(months=train_months)

    while train_end + pd.DateOffset(months=test_months) <= end:
        test_start = train_end
        test_end = train_end + pd.DateOffset(months=test_months)
        splits.append((train_end, test_start, test_end))
        train_end = test_end

    return splits


def get_best_model_predictions(
    results: WalkForwardResults,
    model_name: str = "xgboost",
) -> dict[str, pd.DataFrame]:
    """
    Extract aligned (y_true, y_pred, y_prob) for each feature set from the
    best model. Returns dict with keys 'dc' and 'fixed'.
    """
    output = {}
    for feat_set in ("dc", "fixed"):
        folds = [
            f for f in results.folds
            if f.model_name == model_name and f.feature_set == feat_set
        ]
        if not folds:
            continue
        y_true = np.concatenate([f.y_true for f in folds])
        y_pred = np.concatenate([f.y_pred for f in folds])
        y_prob = np.concatenate([f.y_prob for f in folds])
        output[feat_set] = pd.DataFrame(
            {"y_true": y_true, "y_pred": y_pred}
        )
        for k in range(y_prob.shape[1]):
            output[feat_set][f"prob_{k}"] = y_prob[:, k]
    return output
