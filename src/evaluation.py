"""
Evaluation: Diebold-Mariano test, SHAP analysis, threshold sensitivity.

The Diebold-Mariano (DM) test (Diebold & Mariano 1995) formally tests
whether two forecasting models produce statistically significantly different
loss sequences.  Here we use log-loss per observation as the loss function.

Null hypothesis H0: DC and fixed-interval features produce the same expected
out-of-sample loss. Rejecting H0 (p < 0.05) means the difference is
statistically significant, not just noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats
from sklearn.metrics import log_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from .classifier import WalkForwardResults, FoldResult


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

@dataclass
class DMResult:
    pair: str
    model_name: str
    theta: float
    dm_statistic: float
    p_value: float
    loss_dc_mean: float
    loss_fixed_mean: float
    significant: bool           # p < 0.05, two-tailed

    def __repr__(self) -> str:
        sig = "***" if self.p_value < 0.001 else ("**" if self.p_value < 0.01 else ("*" if self.p_value < 0.05 else ""))
        return (
            f"DM({self.pair}, θ={self.theta:.4f}, {self.model_name}): "
            f"stat={self.dm_statistic:.3f}, p={self.p_value:.4f}{sig} "
            f"[loss_dc={self.loss_dc_mean:.4f} vs fixed={self.loss_fixed_mean:.4f}]"
        )


def diebold_mariano_test(
    results: WalkForwardResults,
    model_name: str = "xgboost",
) -> DMResult:
    """
    Run the Diebold-Mariano test comparing DC vs fixed features for a given model.

    The loss series are aligned by fold index so we compare the same
    out-of-sample periods.
    """
    dc_folds = {
        f.fold: f for f in results.folds
        if f.model_name == model_name and f.feature_set == "dc"
    }
    fx_folds = {
        f.fold: f for f in results.folds
        if f.model_name == model_name and f.feature_set == "fixed"
    }
    common_folds = sorted(set(dc_folds) & set(fx_folds))

    if len(common_folds) < 4:
        raise ValueError(
            f"Too few common folds ({len(common_folds)}) to run DM test."
        )

    # Per-observation log-loss for each fold
    loss_dc_per_obs = []
    loss_fx_per_obs = []

    for fold in common_folds:
        dc_f = dc_folds[fold]
        fx_f = fx_folds[fold]

        classes = sorted(set(dc_f.y_true) | set(fx_f.y_true))
        n_classes = max(classes) + 1

        # Per-observation log-loss
        loss_dc_per_obs.extend(_per_obs_log_loss(dc_f.y_true, dc_f.y_prob, n_classes))
        loss_fx_per_obs.extend(_per_obs_log_loss(fx_f.y_true, fx_f.y_prob, n_classes))

    loss_dc = np.array(loss_dc_per_obs)
    loss_fx = np.array(loss_fx_per_obs)

    d = loss_dc - loss_fx  # loss differential: negative = DC is better

    # Harvey-Leybourne-Newbold small-sample correction
    n = len(d)
    d_bar = d.mean()
    # HAC variance (Newey-West with bandwidth = floor(n^0.25))
    bw = max(1, int(np.floor(n ** 0.25)))
    var_d = _newey_west_variance(d, bw)

    dm_stat = d_bar / np.sqrt(var_d / n)
    # HLN correction: multiply by sqrt((n+1-2h+h(h-1)/n)/n), h=1
    hln_correction = np.sqrt((n + 1 - 2 + 1 / n) / n)
    dm_stat *= hln_correction

    p_value = 2.0 * stats.t.sf(abs(dm_stat), df=n - 1)

    return DMResult(
        pair=results.pair,
        model_name=model_name,
        theta=results.theta,
        dm_statistic=dm_stat,
        p_value=p_value,
        loss_dc_mean=float(loss_dc.mean()),
        loss_fixed_mean=float(loss_fx.mean()),
        significant=p_value < 0.05,
    )


def _per_obs_log_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
) -> list[float]:
    """Compute per-observation log-loss values."""
    losses = []
    for yt, yp in zip(y_true, y_prob):
        # Clip for numerical stability
        p = np.clip(yp[yt], 1e-15, 1 - 1e-15)
        losses.append(-np.log(p))
    return losses


def _newey_west_variance(d: np.ndarray, bw: int) -> float:
    """HAC variance estimate (Newey-West)."""
    n = len(d)
    d_dm = d - d.mean()
    gamma_0 = np.dot(d_dm, d_dm) / n
    nw_sum = 0.0
    for j in range(1, bw + 1):
        gamma_j = np.dot(d_dm[j:], d_dm[:-j]) / n
        nw_sum += (1 - j / (bw + 1)) * gamma_j
    return gamma_0 + 2 * nw_sum


# ---------------------------------------------------------------------------
# SHAP analysis
# ---------------------------------------------------------------------------

def compute_shap_values(
    feature_matrix: pd.DataFrame,
    label_col: str = "regime",
    dc_cols: list[str] | None = None,
    fixed_cols: list[str] | None = None,
    sample_size: int = 5000,
    random_state: int = 42,
) -> tuple[shap.Explanation, list[str]]:
    """
    Train XGBoost on all features (DC + fixed) and compute SHAP values.

    Returns the shap.Explanation object and the list of feature names.
    Uses a random subsample for speed — full dataset is not needed for SHAP
    interpretation.
    """
    if dc_cols is None:
        dc_cols = [c for c in feature_matrix.columns if c.startswith("dc_")]
    if fixed_cols is None:
        fixed_cols = [c for c in feature_matrix.columns if c.startswith("fx_")]

    all_feat_cols = dc_cols + fixed_cols
    df = feature_matrix[all_feat_cols + [label_col]].dropna()

    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state)

    X = df[all_feat_cols].to_numpy(dtype=float)
    y = df[label_col].to_numpy(dtype=int)

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=random_state,
    )
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    return shap_values, all_feat_cols


def plot_shap_summary(
    shap_values: shap.Explanation,
    feature_names: list[str],
    save_path: str | None = None,
) -> plt.Figure:
    """Bar chart of mean |SHAP| per feature, colour-coded DC vs fixed."""
    # shap_values.values shape: (n_samples, n_features, n_classes)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=(0, 2))

    order = np.argsort(mean_abs_shap)[::-1]
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = mean_abs_shap[order]
    colors = ["#1f77b4" if n.startswith("dc_") else "#d62728" for n in sorted_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(sorted_names[::-1], sorted_vals[::-1], color=colors[::-1])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Feature importance (SHAP)\nBlue = DC features, Red = fixed-interval")
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.4f"))
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ---------------------------------------------------------------------------
# Threshold sensitivity analysis
# ---------------------------------------------------------------------------

def threshold_sensitivity(
    all_results: dict[float, WalkForwardResults],
    model_name: str = "xgboost",
) -> pd.DataFrame:
    """
    Compute mean accuracy and f1 for each θ, for both feature sets.
    Returns a tidy DataFrame for plotting.
    """
    rows = []
    for theta, wf_results in all_results.items():
        for feat_set in ("dc", "fixed"):
            folds = [
                f for f in wf_results.folds
                if f.model_name == model_name and f.feature_set == feat_set
            ]
            if not folds:
                continue
            rows.append(
                {
                    "theta": theta,
                    "feature_set": feat_set,
                    "accuracy_mean": np.mean([f.accuracy for f in folds]),
                    "accuracy_std": np.std([f.accuracy for f in folds]),
                    "f1_mean": np.mean([f.f1_macro for f in folds]),
                    "f1_std": np.std([f.f1_macro for f in folds]),
                }
            )
    return pd.DataFrame(rows)


def plot_threshold_sensitivity(
    sensitivity_df: pd.DataFrame,
    metric: str = "f1_mean",
    save_path: str | None = None,
) -> plt.Figure:
    """Line chart of classification metric vs θ for DC and fixed features."""
    fig, ax = plt.subplots(figsize=(7, 4))

    for feat_set, color, label in [
        ("dc", "#1f77b4", "DC features"),
        ("fixed", "#d62728", "Fixed-interval features"),
    ]:
        sub = sensitivity_df[sensitivity_df["feature_set"] == feat_set].sort_values("theta")
        ax.plot(sub["theta"] * 100, sub[metric], marker="o", color=color, label=label)
        std_col = metric.replace("_mean", "_std")
        if std_col in sub.columns:
            ax.fill_between(
                sub["theta"] * 100,
                sub[metric] - sub[std_col],
                sub[metric] + sub[std_col],
                alpha=0.15,
                color=color,
            )

    ax.set_xlabel("Threshold θ (%)")
    ax.set_ylabel(metric.replace("_mean", "").replace("_", " ").title())
    ax.set_title("Classification performance vs DC threshold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
