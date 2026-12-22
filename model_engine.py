from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ARTIFACT_DIR = Path(__file__).resolve().parent
REGIME_MODEL_PATH = ARTIFACT_DIR / "market_regime_model.pkl"


def fit_unsupervised_market_model(
    location_df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> dict:
    """Learn market clusters and price/yield anomalies without manual tier rules."""
    if location_df.empty:
        return {"clusters": pd.Series(dtype=int), "anomalies": pd.Series(dtype=int)}

    features = location_df[["estimated_price", "cagr", "rental_yield"]].copy()
    features["log_price"] = np.log1p(features["estimated_price"].clip(lower=0))
    X = features[["log_price", "cagr", "rental_yield"]].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    effective_clusters = min(n_clusters, len(location_df))
    if effective_clusters >= 2:
        kmeans = KMeans(n_clusters=effective_clusters, n_init=10, random_state=random_state)
        cluster_ids = kmeans.fit_predict(X_scaled)
    else:
        kmeans = None
        cluster_ids = np.zeros(len(location_df), dtype=int)

    if len(location_df) >= 5:
        iso = IsolationForest(contamination=0.1, random_state=random_state)
        # -1 = anomaly/outlier, 1 = normal market pattern
        anomaly_flags = iso.fit_predict(X_scaled)
    else:
        iso = None
        anomaly_flags = np.ones(len(location_df), dtype=int)

    bundle = {
        "scaler": scaler,
        "kmeans": kmeans,
        "iso": iso,
        "feature_cols": ["log_price", "cagr", "rental_yield"],
    }
    joblib.dump(bundle, REGIME_MODEL_PATH)

    return {
        "cluster_ids": cluster_ids,
        "anomaly_flags": anomaly_flags,
        "bundle": bundle,
    }


def apply_unsupervised_signals(location_df: pd.DataFrame, auto_fit: bool = True) -> pd.DataFrame:
    """Attach learned regime labels and anomaly flags to a location DataFrame."""
    df = location_df.copy()
    if df.empty:
        df["regime_cluster"] = []
        df["is_market_anomaly"] = []
        return df

    if not REGIME_MODEL_PATH.exists() and auto_fit:
        fit_unsupervised_market_model(df)

    if not REGIME_MODEL_PATH.exists():
        df["regime_cluster"] = 0
        df["is_market_anomaly"] = False
        return df

    bundle = joblib.load(REGIME_MODEL_PATH)
    features = pd.DataFrame(
        {
            "log_price": np.log1p(df["estimated_price"].clip(lower=0)),
            "cagr": df["cagr"],
            "rental_yield": df["rental_yield"],
        }
    )
    X_scaled = bundle["scaler"].transform(features[bundle["feature_cols"]].to_numpy(dtype=float))

    if bundle["kmeans"] is not None:
        df["regime_cluster"] = bundle["kmeans"].predict(X_scaled)
    else:
        df["regime_cluster"] = 0

    if bundle["iso"] is not None and len(df) >= 5:
        df["is_market_anomaly"] = bundle["iso"].predict(X_scaled) == -1
    else:
        df["is_market_anomaly"] = False

    return df