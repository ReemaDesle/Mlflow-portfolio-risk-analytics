"""
MLflow Experiment Tracker — Volatility Intelligence Pipeline
Tracks two runs: "Baseline" (18 data points) vs "Improved" (1332 data points)
"""

import mlflow
import mlflow.sklearn
import mlflow.pyfunc
import pickle
import json
import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION — edit these paths to match your files
# ─────────────────────────────────────────────

EXPERIMENT_NAME = "Volatility_Intelligence_Pipeline"

# Load extracted metrics
try:
    with open("extracted_metrics.json", "r") as f:
        EXTRACTED = json.load(f)
except Exception as e:
    print(f"Error loading extracted_metrics.json: {e}")
    EXTRACTED = {}

RUNS = {
    "Baseline_18pts": {
        "data_points": 18,
        "description": "Initial scraping volume — 18 data points",
        "tags": {"scraping_volume": "low", "data_points": "18", "shock_events": str(EXTRACTED.get("Baseline_18pts", {}).get("shocks", 0))},

        "m1": {
            "metrics": {
                "f1_calibrated_conservative": EXTRACTED.get("Baseline_18pts", {}).get("m1_f1", 0.0),
                "f1_calibrated_moderate": EXTRACTED.get("Baseline_18pts", {}).get("m1_f1", 0.0),
                "f1_calibrated_aggressive": EXTRACTED.get("Baseline_18pts", {}).get("m1_f1", 0.0),
                "auc_roc_moderate": EXTRACTED.get("Baseline_18pts", {}).get("m1_auc", 0.5),
            },
            "params": {"algorithm": "RandomForest"}
        },
        "m2": {
            "metrics": {
                "mae_recovery_days": EXTRACTED.get("Baseline_18pts", {}).get("m2_mae", 0.0),
                "r2_recovery": EXTRACTED.get("Baseline_18pts", {}).get("m2_r2", 0.0),
            },
            "params": {"algorithm": "GradientBoostingRegressor"}
        },
        "m3": {
            "metrics": {
                "r2_ridge": EXTRACTED.get("Baseline_18pts", {}).get("m3_r2", 0.0),
                "mae_ridge": EXTRACTED.get("Baseline_18pts", {}).get("m3_mae", 0.0),
            }
        },
        "m4": {
            "metrics": {
                "granger_significant_pairs": EXTRACTED.get("Baseline_18pts", {}).get("m4_sig_pairs", 0),
            }
        },
        "m5": {
            "metrics": {
                "r2_moderate": EXTRACTED.get("Baseline_18pts", {}).get("m5_r2", 0.0),
            }
        },
        "m6": {
            "metrics": {
                "optimal_silhouette": EXTRACTED.get("Baseline_18pts", {}).get("m6_silhouette", 0.0),
            }
        },
        "pipeline": {"metrics": {}}
    },
    "Improved_1332pts": {
        "data_points": EXTRACTED.get("Improved_1332pts", {}).get("data_points", 1332),
        "description": "Improved scraping volume — 1332 data points",
        "tags": {"scraping_volume": "high", "data_points": str(EXTRACTED.get("Improved_1332pts", {}).get("data_points", 1332)), "shock_events": str(EXTRACTED.get("Improved_1332pts", {}).get("shocks", 0))},

        "m1": {
            "metrics": {
                "f1_calibrated_conservative": EXTRACTED.get("Improved_1332pts", {}).get("m1_f1", 0.0),
                "f1_calibrated_moderate": EXTRACTED.get("Improved_1332pts", {}).get("m1_f1", 0.0),
                "f1_calibrated_aggressive": EXTRACTED.get("Improved_1332pts", {}).get("m1_f1", 0.0),
                "auc_roc_moderate": EXTRACTED.get("Improved_1332pts", {}).get("m1_auc", 0.5),
            },
            "params": {"algorithm": "XGBoost"}
        },
        "m2": {
            "metrics": {
                "mae_recovery_days": EXTRACTED.get("Improved_1332pts", {}).get("m2_mae", 0.0),
                "r2_recovery": EXTRACTED.get("Improved_1332pts", {}).get("m2_r2", 0.0),
            }
        },
        "m3": {
            "metrics": {
                "r2_ridge": EXTRACTED.get("Improved_1332pts", {}).get("m3_r2", 0.0),
                "mae_ridge": EXTRACTED.get("Improved_1332pts", {}).get("m3_mae", 0.0),
            }
        },
        "m4": {
            "metrics": {
                "granger_significant_pairs": EXTRACTED.get("Improved_1332pts", {}).get("m4_sig_pairs", 0),
            }
        },
        "m5": {
            "metrics": {
                "r2_moderate": EXTRACTED.get("Improved_1332pts", {}).get("m5_r2", 0.0),
            }
        },
        "m6": {
            "metrics": {
                "optimal_silhouette": EXTRACTED.get("Improved_1332pts", {}).get("m6_silhouette", 0.0),
            }
        },
        "pipeline": {"metrics": {}}
    }
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_pkl(path):
    """Load a pickle file, return None if missing."""
    p = Path(path)
    if not p.exists():
        print(f"  [WARN] pkl not found: {path}")
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def load_granger_csv(path):
    """
    Parse m4_granger_results.csv and return aggregate metrics.
    Expected columns (flexible): domain_from, domain_to, lag, p_value
    """
    p = Path(path)
    if not p.exists():
        print(f"  [WARN] CSV not found: {path}")
        return {}
    df = pd.read_csv(p)
    # Try to detect p-value column
    pval_col = next((c for c in df.columns if "p_val" in c.lower() or "pvalue" in c.lower()), None)
    lag_col  = next((c for c in df.columns if "lag" in c.lower()), None)
    metrics = {}
    if pval_col:
        metrics["granger_significant_pairs"] = int((df[pval_col] < 0.05).sum())
    if lag_col:
        metrics["avg_optimal_lag"] = float(df[lag_col].mean())
        metrics["max_lag_tested"]  = int(df[lag_col].max())
    return metrics


def log_nested_run(parent_run_id, run_name, model_key, model_config, run_data_points):
    """Log a child run for a single model within a parent experiment run."""
    with mlflow.start_run(run_name=run_name, nested=True) as child_run:
        # Tag
        mlflow.set_tag("model", model_key.upper())
        mlflow.set_tag("data_points", run_data_points)

        # Params
        for k, v in model_config.get("params", {}).items():
            mlflow.log_param(k, v)

        # Metrics (skip None — not available for this run)
        for k, v in model_config.get("metrics", {}).items():
            if v is not None:
                mlflow.log_metric(k, float(v))

        # Log M4 CSV-derived metrics if present
        if "results_csv" in model_config:
            csv_metrics = load_granger_csv(model_config["results_csv"])
            for k, v in csv_metrics.items():
                mlflow.log_metric(k, float(v))
            # Attach raw CSV as artifact
            if Path(model_config["results_csv"]).exists():
                mlflow.log_artifact(model_config["results_csv"], artifact_path="granger_results")

        # Log pkl model artifact
        if "model_path" in model_config:
            model_obj = load_pkl(model_config["model_path"])
            if model_obj is not None:
                try:
                    mlflow.sklearn.log_model(model_obj, artifact_path=f"{model_key}_model")
                    print(f"    [OK] Logged {model_key.upper()} model as sklearn artifact")
                except Exception:
                    # Fallback: log raw pkl as artifact
                    mlflow.log_artifact(model_config["model_path"], artifact_path=f"{model_key}_model")
                    print(f"    [OK] Logged {model_key.upper()} pkl as artifact (non-sklearn)")

        return child_run.info.run_id


# ---------------------------------------------
# MAIN EXPERIMENT RUNNER
# ---------------------------------------------

def run_experiment():
    # Use SQLite backend — simplest local setup
    mlflow.set_tracking_uri("sqlite:///mlflow_volatility.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    logged_run_ids = {}

    for run_label, run_data in RUNS.items():
        print(f"\n{'='*60}")
        print(f"  Logging run: {run_label}  ({run_data['data_points']} data points)")
        print(f"{'='*60}")

        with mlflow.start_run(run_name=run_label) as parent_run:
            # Parent-level tags & params
            mlflow.set_tag("description", run_data["description"])
            mlflow.set_tag("scraping_volume", run_data["tags"]["scraping_volume"])
            mlflow.log_param("data_points", run_data["data_points"])
            mlflow.log_param("run_timestamp", datetime.now().isoformat())

            child_ids = {}

            # -> M1 
            print("  -> M1 Shock Classifier")
            child_ids["m1"] = log_nested_run(
                parent_run.info.run_id, f"{run_label}_M1_ShockClassifier",
                "m1", run_data["m1"], run_data["data_points"]
            )

            # -> M2 
            print("  -> M2 Recovery Predictor")
            child_ids["m2"] = log_nested_run(
                parent_run.info.run_id, f"{run_label}_M2_RecoveryPredictor",
                "m2", run_data["m2"], run_data["data_points"]
            )

            # -> M3 
            print("  -> M3 Portfolio Risk Scorer")
            child_ids["m3"] = log_nested_run(
                parent_run.info.run_id, f"{run_label}_M3_RiskScorer",
                "m3", run_data["m3"], run_data["data_points"]
            )

            # -> M4 
            print("  -> M4 Cross-Domain Lag Predictor")
            child_ids["m4"] = log_nested_run(
                parent_run.info.run_id, f"{run_label}_M4_GrangerLag",
                "m4", run_data["m4"], run_data["data_points"]
            )

            # -> M5 
            print("  -> M5 Sentiment-Volatility Regression")
            child_ids["m5"] = log_nested_run(
                parent_run.info.run_id, f"{run_label}_M5_SentimentReg",
                "m5", run_data["m5"], run_data["data_points"]
            )

            # -> M6 
            print("  -> M6 Portfolio Clustering")
            child_ids["m6"] = log_nested_run(
                parent_run.info.run_id, f"{run_label}_M6_Clustering",
                "m6", run_data["m6"], run_data["data_points"]
            )

            # -> Pipeline / EDA 
            print("  -> Pipeline / EDA signal metrics")
            with mlflow.start_run(run_name=f"{run_label}_Pipeline_EDA", nested=True):
                mlflow.set_tag("model", "PIPELINE_EDA")
                for k, v in run_data["pipeline"]["metrics"].items():
                    if v is not None:
                        mlflow.log_metric(k, float(v))

            logged_run_ids[run_label] = {
                "parent": parent_run.info.run_id,
                "children": child_ids
            }
            print(f"  [OK] Parent run ID: {parent_run.info.run_id}")

    # Save run ID manifest for the comparison report
    with open("run_ids.json", "w") as f:
        json.dump(logged_run_ids, f, indent=2)
    print("  [OK] Run IDs saved to run_ids.json")
    print("-> Start the UI with:  mlflow ui --backend-store-uri sqlite:///mlflow_volatility.db")
    return logged_run_ids


if __name__ == "__main__":
    run_experiment()