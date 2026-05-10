"""
Full pipeline: data → features → labels → walk-forward CV → evaluation.

Run with:  uv run python scripts/run_pipeline.py
Results land in results/metrics/, results/figures/, results/shap/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_or_fetch, mid_price
from src.dc_events import run_threshold_sweep
from src.features import build_feature_matrix
from src.labels import label_regimes, regime_summary, validate_known_episodes
from src.classifier import walk_forward_cv
from src.evaluation import (
    diebold_mariano_test,
    compute_shap_values,
    plot_shap_summary,
    threshold_sensitivity,
    plot_threshold_sensitivity,
)

PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]
THETAS = [0.0005, 0.001, 0.0025, 0.005]
PRIMARY_THETA = 0.001
TRAIN_MONTHS = 6
TEST_MONTHS = 1
# Downsample feature matrix before classification to reduce training time.
# DC features are computed on full 1-min data; classifier trains on hourly rows.
CLASSIFIER_RESAMPLE = "15min"

Path("results/metrics").mkdir(parents=True, exist_ok=True)
Path("results/figures").mkdir(parents=True, exist_ok=True)
Path("results/shap").mkdir(parents=True, exist_ok=True)


def run_pair(pair: str) -> dict:
    print(f"\n{'='*60}")
    print(f"  {pair}")
    print(f"{'='*60}")

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    df = load_or_fetch(pair, start="2010-01-01", end="2023-12-31")
    prices = mid_price(df)
    print(f"  {len(prices):,} 1-min bars  [{prices.index.min().date()} → {prices.index.max().date()}]")

    # ------------------------------------------------------------------
    # 2. Regime labels (independent of features)
    # ------------------------------------------------------------------
    print("  Computing Hurst labels …")
    labels = label_regimes(prices, window=500, min_periods=200)
    summary = regime_summary(labels, prices)
    print(summary.to_string())

    # Save regime label chart
    _plot_regime_labels(prices, labels, pair)

    # Validate known episodes (only meaningful for USDJPY)
    if pair == "USDJPY":
        val = validate_known_episodes(labels)
        print("\n  Episode validation:")
        print(val.to_string())

    # ------------------------------------------------------------------
    # 3. Walk-forward CV at each theta
    # ------------------------------------------------------------------
    all_wf: dict[float, object] = {}

    for theta in THETAS:
        print(f"\n  theta={theta:.4f} - building features ...")
        feat_matrix = build_feature_matrix(prices, theta=theta, label_series=labels)
        feat_matrix = feat_matrix.dropna()
        # Downsample for classifier: last value per interval, mode for regime label.
        feat_cols = [c for c in feat_matrix.columns if c != "regime"]
        feat_rs = feat_matrix[feat_cols].resample(CLASSIFIER_RESAMPLE).last()
        def _mode_label(x):
            m = x.dropna()
            return int(m.mode().iloc[0]) if len(m) > 0 and len(m.mode()) > 0 else np.nan
        lbl_rs  = feat_matrix["regime"].resample(CLASSIFIER_RESAMPLE).apply(_mode_label)
        feat_matrix = feat_rs.join(lbl_rs).dropna()
        print(f"    feature matrix (resampled {CLASSIFIER_RESAMPLE}): {feat_matrix.shape}")

        print(f"  theta={theta:.4f} - walk-forward CV ...")
        wf = walk_forward_cv(
            feat_matrix,
            train_months=TRAIN_MONTHS,
            test_months=TEST_MONTHS,
            pair=pair,
            theta=theta,
        )
        all_wf[theta] = wf

        fold_summary = wf.summary()
        means = fold_summary.groupby(["model", "feature_set"])[
            ["accuracy", "f1_macro", "log_loss"]
        ].mean().round(4)
        print(means.to_string())
        fold_summary.to_csv(f"results/metrics/{pair}_theta{theta:.4f}_folds.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Diebold-Mariano tests (at each theta, best model = xgboost)
    # ------------------------------------------------------------------
    print("\n  Diebold-Mariano tests (XGBoost):")
    dm_results = []
    for theta, wf in all_wf.items():
        try:
            dm = diebold_mariano_test(wf, model_name="xgboost")
            print(f"  {dm}")
            dm_results.append(
                {
                    "pair": pair,
                    "theta": theta,
                    "dm_stat": dm.dm_statistic,
                    "p_value": dm.p_value,
                    "significant": dm.significant,
                    "loss_dc": dm.loss_dc_mean,
                    "loss_fixed": dm.loss_fixed_mean,
                }
            )
        except Exception as e:
            print(f"  DM test failed at θ={theta}: {e}")

    pd.DataFrame(dm_results).to_csv(f"results/metrics/{pair}_dm_results.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Threshold sensitivity plot
    # ------------------------------------------------------------------
    sens_df = threshold_sensitivity(all_wf, model_name="xgboost")
    plot_threshold_sensitivity(
        sens_df, metric="f1_mean",
        save_path=f"results/figures/{pair}_threshold_sensitivity.png",
    )
    plt.close("all")
    sens_df.to_csv(f"results/metrics/{pair}_sensitivity.csv", index=False)

    # ------------------------------------------------------------------
    # 6. SHAP (at primary theta, full data)
    # ------------------------------------------------------------------
    print(f"\n  SHAP analysis (theta={PRIMARY_THETA}) ...")
    feat_matrix_full = build_feature_matrix(prices, theta=PRIMARY_THETA, label_series=labels).dropna()
    # Use resampled version for SHAP (same as classifier input)
    _fc = [c for c in feat_matrix_full.columns if c != "regime"]
    feat_matrix = feat_matrix_full[_fc].resample(CLASSIFIER_RESAMPLE).last().join(
        feat_matrix_full["regime"].resample(CLASSIFIER_RESAMPLE).apply(_mode_label)
    ).dropna()
    try:
        shap_vals, feat_names = compute_shap_values(feat_matrix, sample_size=5000)
        plot_shap_summary(
            shap_vals, feat_names,
            save_path=f"results/shap/{pair}_shap_summary.png",
        )
        plt.close("all")
        print(f"  SHAP saved.")
    except Exception as e:
        print(f"  SHAP failed: {e}")

    return {"pair": pair, "dm": dm_results, "regime_summary": summary.to_dict()}


def _plot_regime_labels(prices: pd.Series, labels: pd.Series, pair: str):
    regime_colors = {0: "#d62728", 1: "#ff7f0e", 2: "#2ca02c"}
    regime_names  = {0: "Mean-reverting", 1: "Choppy", 2: "Trending"}

    # Downsample to daily for plotting (too many points otherwise)
    prices_d = prices.resample("1D").last().dropna()
    def _daily_mode(x):
        m = x.dropna()
        return int(m.mode().iloc[0]) if len(m) > 0 and len(m.mode()) > 0 else np.nan
    labels_d = labels.resample("1D").apply(_daily_mode).dropna()

    fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    axes[0].plot(prices_d.index, prices_d.values, lw=0.6, color="#333")
    axes[0].set_ylabel("Price")
    axes[0].set_title(f"{pair}  2010–2023  |  Hurst regime labels (daily dominant)")

    for regime_id, color in regime_colors.items():
        mask = labels_d == regime_id
        axes[1].fill_between(
            labels_d.index, 0, mask.astype(float),
            where=mask, color=color, alpha=0.8,
            label=regime_names[regime_id],
        )
    axes[1].set_yticks([])
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_ylabel("Regime")

    plt.tight_layout()
    fig.savefig(f"results/figures/{pair}_regime_labels.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    all_results = {}
    for pair in PAIRS:
        all_results[pair] = run_pair(pair)

    # Combined DM summary table
    dm_rows = [row for r in all_results.values() for row in r["dm"]]
    dm_df = pd.DataFrame(dm_rows)
    if not dm_df.empty:
        print("\n\n=== FINAL: Diebold-Mariano Summary ===")
        print(dm_df.to_string(index=False))
        dm_df.to_csv("results/metrics/all_dm_summary.csv", index=False)

    print("\nDone. Results in results/")
