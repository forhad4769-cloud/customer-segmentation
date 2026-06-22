"""
rfm.py

Synthetic retail transaction data generation, RFM scoring,
and K-Means customer segmentation — all in memory, no file dependency.

RFM stands for:
  Recency   — how recently did the customer buy?
  Frequency — how often do they buy?
  Monetary  — how much do they spend in total?

Customers are clustered into 5 segments using K-Means on
standardised RFM scores, then labelled with business-friendly names
based on which cluster centroid they land in.
"""

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ #
#  Config                                                              #
# ------------------------------------------------------------------ #

SEED = 42
TODAY = date(2026, 6, 21)
DATA_START = date(2023, 1, 1)
N_CUSTOMERS = 1200
N_SEGMENTS = 5

CATEGORIES = [
    "Electronics", "Fashion", "Home & Living", "Beauty & Health",
    "Sports & Outdoors", "Books & Stationery", "Groceries", "Toys & Games",
]

CHANNELS = {
    "Mobile app": 0.42,
    "Website": 0.33,
    "In-store": 0.18,
    "Social commerce": 0.07,
}

LOCATIONS = {
    "Dhaka": 0.38, "Chattogram": 0.18, "Sylhet": 0.10,
    "Rajshahi": 0.10, "Khulna": 0.09, "Barishal": 0.08, "Rangpur": 0.07,
}

# Segment profiles used to generate realistic customer behaviour
# (recency_mean, frequency_mean, monetary_mean, recency_std, frequency_std, monetary_std)
SEGMENT_PROFILES = {
    "Champions":        (10,  18, 18000, 8,  5,  7000),
    "Loyal Customers":  (30,  12, 10000, 15, 4,  4000),
    "At Risk":          (90,   5,  5000, 25, 2,  2500),
    "New Customers":    (15,   2,  2500, 8,  1,  1200),
    "Lost":             (200,  2,  1500, 40, 1,   800),
}

SEGMENT_WEIGHTS = [0.18, 0.27, 0.22, 0.18, 0.15]


def _wc(d):
    return random.choices(list(d.keys()), weights=list(d.values()), k=1)[0]


# ------------------------------------------------------------------ #
#  Data generation                                                     #
# ------------------------------------------------------------------ #

def _generate_transactions() -> pd.DataFrame:
    """Generate one row per customer with their full transaction summary."""
    random.seed(SEED)
    rng = np.random.default_rng(SEED)

    segment_names = list(SEGMENT_PROFILES.keys())
    rows = []

    for cust_id in range(1, N_CUSTOMERS + 1):
        segment = random.choices(segment_names, weights=SEGMENT_WEIGHTS, k=1)[0]
        r_mean, f_mean, m_mean, r_std, f_std, m_std = SEGMENT_PROFILES[segment]

        recency_days = max(1, int(rng.normal(r_mean, r_std)))
        frequency    = max(1, int(rng.normal(f_mean, f_std)))
        monetary     = max(200, float(rng.normal(m_mean, m_std)))

        last_purchase = TODAY - timedelta(days=recency_days)
        first_purchase_days_ago = recency_days + int(rng.exponential(60 * frequency))
        first_purchase = max(
            DATA_START,
            TODAY - timedelta(days=first_purchase_days_ago)
        )
        avg_order_value = round(monetary / frequency, 2)
        preferred_category = random.choice(CATEGORIES)
        channel = _wc(CHANNELS)
        location = _wc(LOCATIONS)
        age = int(np.clip(rng.normal(32, 9), 18, 65))

        rows.append({
            "customer_id":        f"CUST{cust_id:04d}",
            "age":                age,
            "location":           location,
            "channel":            channel,
            "preferred_category": preferred_category,
            "first_purchase_date": pd.Timestamp(first_purchase),
            "last_purchase_date":  pd.Timestamp(last_purchase),
            "recency_days":       recency_days,
            "frequency":          frequency,
            "monetary_bdt":       round(monetary, 2),
            "avg_order_value":    avg_order_value,
            "true_segment":       segment,   # ground truth label for reference
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
#  RFM scoring & K-Means segmentation                                  #
# ------------------------------------------------------------------ #

def _rfm_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign 1–5 quintile scores for each RFM dimension.
    Recency is inverted: lower recency_days = better score (bought more recently).
    """
    out = df.copy()
    out["r_score"] = pd.qcut(out["recency_days"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["f_score"] = pd.qcut(out["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["m_score"] = pd.qcut(out["monetary_bdt"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["rfm_score"] = out["r_score"] + out["f_score"] + out["m_score"]
    return out


def _cluster_and_label(df: pd.DataFrame, n_clusters: int = N_SEGMENTS) -> pd.DataFrame:
    """
    K-Means on standardised [recency, frequency, monetary].
    Clusters are then mapped to business-friendly segment labels
    based on each cluster's mean recency and frequency (so the
    label assignment is data-driven, not hard-coded to a cluster index).
    """
    features = df[["recency_days", "frequency", "monetary_bdt"]].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    km = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
    df = df.copy()
    df["cluster"] = km.fit_predict(scaled)

    # Characterise each cluster by its centroid (in original scale)
    centroids = scaler.inverse_transform(km.cluster_centers_)
    centroid_df = pd.DataFrame(centroids, columns=["recency", "frequency", "monetary"])

    # Sort clusters: low recency + high frequency = best customers
    centroid_df["score"] = -centroid_df["recency"] + centroid_df["frequency"] * 10 + centroid_df["monetary"] / 1000
    rank_order = centroid_df["score"].rank(ascending=False).astype(int)

    label_map = {
        1: "Champions",
        2: "Loyal Customers",
        3: "At Risk",
        4: "New Customers",
        5: "Lost",
    }
    cluster_to_label = {cluster_idx: label_map[rank_order[cluster_idx]] for cluster_idx in range(n_clusters)}
    df["segment"] = df["cluster"].map(cluster_to_label)

    return df


# ------------------------------------------------------------------ #
#  Public API                                                          #
# ------------------------------------------------------------------ #

def load_data() -> pd.DataFrame:
    """
    Generate synthetic customer data, compute RFM scores,
    run K-Means segmentation, and return the enriched DataFrame.
    This is the single entry point used by app.py.
    """
    df = _generate_transactions()
    df = _rfm_scores(df)
    df = _cluster_and_label(df)
    return df


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-segment: customer count, avg recency, avg frequency, avg spend."""
    return (
        df.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary_bdt=("monetary_bdt", "mean"),
            avg_order_value=("avg_order_value", "mean"),
        )
        .round(1)
        .sort_values("avg_monetary_bdt", ascending=False)
    )


def channel_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["segment", "channel"]).size().reset_index(name="customers")


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["segment", "preferred_category"]).size().reset_index(name="customers")
