#!/usr/bin/env python
"""
ML-based anomaly detection for suspicious claims.

Reads:
    data/processed/fraud.db
        - claims_with_rules  (output of rules_engine.py)

Does:
    - Build feature matrix from claims_with_rules.
    - Train an IsolationForest anomaly detector (unsupervised).
    - Compute per-claim anomaly score & ML-based suspicious flag.
    - Combine rule-based and ML-based suspicion into:
        - ml_anomaly_score
        - ml_is_suspicious
        - combined_is_suspicious
        - suspicion_source ("rule_only", "ml_only", "both", "none")

Writes:
    data/processed/fraud.db
        - claims_with_rules          (overwritten with extra ML columns)
        - suspicious_claims          (overwritten with combined suspicious claims)

"""

import os
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler




processed_dir = os.path.join("data", "processed")
db_path = os.path.join(processed_dir, "fraud.db")

# IsolationForest config
random_seed = 42
contamination = 0.05  # expected fraction of anomalies (tuneable)




def ensure_db_exists():
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite DB not found at: {db_path}")


def load_claims_with_rules() -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM claims_with_rules", conn)
    conn.close()

    # Ensure claim_date is datetime if present
    if "claim_date" in df.columns:
        df["claim_date"] = pd.to_datetime(df["claim_date"])

    return df


def build_feature_matrix(df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):

    df = df.copy()

    # Ensure claim_day_of_week exists
    if "claim_day_of_week" not in df.columns and "claim_date" in df.columns:
        df["claim_day_of_week"] = df["claim_date"].dt.day_name()

    # Choose numeric feature columns
    numeric_cols = []
    if "claim_amount" in df.columns:
        numeric_cols.append("claim_amount")
    if "provider_total_claims" in df.columns:
        numeric_cols.append("provider_total_claims")
    if "provider_avg_claim_amount" in df.columns:
        numeric_cols.append("provider_avg_claim_amount")

    # Choose categorical columns
    cat_cols = []
    if "specialty_clean" in df.columns:
        cat_cols.append("specialty_clean")
    elif "specialty" in df.columns:
        cat_cols.append("specialty")
    if "claim_day_of_week" in df.columns:
        cat_cols.append("claim_day_of_week")

    if not numeric_cols:
        raise ValueError("No numeric features available for anomaly detection.")
    if not cat_cols:
        print("[ml_anomaly_detection] Warning: No categorical features found; using numeric only.")

    # Drop rows with missing numeric values
    df_feat = df[numeric_cols + cat_cols].copy()
    df_feat = df_feat.dropna(subset=numeric_cols)

    # Keep index mapping to original df
    valid_idx = df_feat.index

    # One-hot encode categorical features
    if cat_cols:
        df_cat = pd.get_dummies(df_feat[cat_cols].astype(str), prefix=cat_cols)
        X_numeric = df_feat[numeric_cols].copy()
        X = pd.concat([X_numeric, df_cat], axis=1)
    else:
        X = df_feat[numeric_cols].copy()

    # Standardize numeric columns
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    return X, df.loc[valid_idx]


def run_isolation_forest(X: pd.DataFrame) -> (np.ndarray, np.ndarray):

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_seed,
        n_jobs=-1,
    )
    iso.fit(X)

    # decision_function: higher = more normal; lower = more anomalous
    decision_scores = iso.decision_function(X)
    # Convert to anomaly score: higher = more anomalous
    anomaly_scores = -decision_scores

    preds = iso.predict(X)  # -1 for anomalies, 1 for normal

    return preds, anomaly_scores


def add_ml_columns_to_df(df_all: pd.DataFrame, df_valid: pd.DataFrame,
                         preds: np.ndarray, anomaly_scores: np.ndarray) -> pd.DataFrame:

    df_all = df_all.copy()

    # Initialize columns
    df_all["ml_is_suspicious"] = 0
    df_all["ml_anomaly_score"] = np.nan

    # Assign to valid indices
    df_all.loc[df_valid.index, "ml_is_suspicious"] = (preds == -1).astype(int)
    df_all.loc[df_valid.index, "ml_anomaly_score"] = anomaly_scores

    # Combined suspicion (rule OR ML)
    if "is_suspicious_rule_based" in df_all.columns:
        rule_flag = df_all["is_suspicious_rule_based"].astype(bool)
    else:
        # Fallback if missing
        rule_flag = False

    ml_flag = df_all["ml_is_suspicious"].astype(bool)

    df_all["combined_is_suspicious"] = (rule_flag | ml_flag).astype(int)

    # Label source
    def label_source(row):
        r = bool(row.get("is_suspicious_rule_based", False))
        m = bool(row.get("ml_is_suspicious", False))
        if r and m:
            return "both"
        elif r and not m:
            return "rule_only"
        elif m and not r:
            return "ml_only"
        else:
            return "none"

    df_all["suspicion_source"] = df_all.apply(label_source, axis=1)

    return df_all


def write_back_to_db(df_all: pd.DataFrame):

    conn = sqlite3.connect(db_path)

    # Overwrite claims_with_rules with ML columns included
    df_all.to_sql("claims_with_rules", conn, if_exists="replace", index=False)

    # Build combined suspicious claims subset
    suspicious = df_all[df_all["combined_is_suspicious"] == 1].copy()
    suspicious.to_sql("suspicious_claims", conn, if_exists="replace", index=False)

    conn.close()

    print(f"[ml_anomaly_detection] Updated claims_with_rules rows: {len(df_all)}")
    print(f"[ml_anomaly_detection] Combined suspicious_claims rows: {len(suspicious)}")
    print("[ml_anomaly_detection] Suspicion source distribution:")
    print(suspicious["suspicion_source"].value_counts())



def main():
    print("=== ML anomaly detection started ===")
    ensure_db_exists()

    print("Loading claims_with_rules from DB...")
    df_all = load_claims_with_rules()
    print(f"Rows loaded: {len(df_all)}")

    print("Building feature matrix...")
    X, df_valid = build_feature_matrix(df_all)
    print(f"Feature matrix shape: {X.shape}, valid rows: {len(df_valid)}")

    print("Training IsolationForest and computing anomaly scores...")
    preds, anomaly_scores = run_isolation_forest(X)

    print("Adding ML columns to DataFrame...")
    df_with_ml = add_ml_columns_to_df(df_all, df_valid, preds, anomaly_scores)

    print("Writing updated tables back to SQLite...")
    write_back_to_db(df_with_ml)

    print("=== ML anomaly detection completed successfully ===")
    print("Now rerun build_index.py to rebuild the RAG index on updated suspicious_claims.")


if __name__ == "__main__":
    main()
