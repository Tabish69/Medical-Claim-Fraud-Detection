#!/usr/bin/env python
"""
Rule-based fraud detection engine.

Reads:
    data/processed/fraud.db
        - claims_enriched

Writes:
    data/processed/fraud.db
        - claims_with_rules
        - suspicious_claims
"""

import os
import sqlite3
import numpy as np
import pandas as pd



processed_dir = os.path.join("data", "processed")
db_path = os.path.join(processed_dir, "fraud.db")

# Thresholds / rule configs
abnor_thresh=3.0        # amount > mean + k*std
high_freq_claim_thresh=15      # claims/day/provider

# Mapping from code tags to specialty for mismatch checks
CODE_TAG_SPECIALTY_MAP = {
    "CARD":"Cardiology",
    "ONC":"Oncology",
    "ORTHO":"Orthopedics",
    "NEURO":"Neurology",
    "PED":"Pediatrics",
}


def ensure_db_exists():
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite DB not found at: {db_path}")


def load_claims_enriched() -> pd.DataFrame:

    conn=sqlite3.connect(db_path)
    df=pd.read_sql("SELECT * FROM claims_enriched", conn)
    conn.close()

    # Ensure claim_date is datetime
    if "claim_date" in df.columns:
        df["claim_date"]=pd.to_datetime(df["claim_date"])

    return df


def extract_code_tag(code: str) -> str | None:

    if not isinstance(code, str):
        return None
    parts=code.split("_")
    if len(parts) < 3:
        return None
    return parts[1]  # e.g., "CARD"


def code_tag_to_specialty(tag: str | None) -> str | None:
    if tag is None:
        return None
    return CODE_TAG_SPECIALTY_MAP.get(tag)


def _append_rule_label(current: str, label: str) -> str:

    if not current or current == "nan":
        return label
    existing=current.split(";")
    if label in existing:
        return current
    return current + ";" + label



def apply_duplicate_billing_rule(df: pd.DataFrame) -> pd.DataFrame:

    required_cols = ["patient_id", "provider_id", "claim_date", "procedure_code"]
    for col in required_cols:
        if col not in df.columns:
            df["rule_duplicate_billing"] = False
            return df

    grp_sizes = (
        df.groupby(["patient_id", "provider_id", "claim_date", "procedure_code"])
        .size()
        .rename("dup_group_size")
    )

    df=df.join(grp_sizes, on=["patient_id", "provider_id", "claim_date", "procedure_code"])
    df["rule_duplicate_billing"]=df["dup_group_size"] > 1
    df.drop(columns=["dup_group_size"], inplace=True)

    return df


def apply_abnormal_amount_rule(df: pd.DataFrame) -> pd.DataFrame:

    if "claim_amount" not in df.columns:
        df["rule_abnormal_amount"] = False
        return df

    # choose best specialty column
    spec_col = "specialty_clean" if "specialty_clean" in df.columns else "specialty"
    if spec_col not in df.columns:
        df["rule_abnormal_amount"]=False
        return df

    valid_mask = df["claim_amount"].notna() & df[spec_col].notna()
    df["rule_abnormal_amount"]=False

    if not valid_mask.any():
        return df

    sub=df.loc[valid_mask, [spec_col, "claim_amount"]].copy()

    stats= (
        sub.groupby(spec_col)["claim_amount"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "amt_mean", "std": "amt_std"})
    )

    df=df.merge(
        stats,
        left_on=spec_col,
        right_index=True,
        how="left",
    )

    # avoid NaN std
    df["amt_std"]=df["amt_std"].fillna(0)

    threshold=df["amt_mean"] + abnor_thresh * df["amt_std"]
    df["rule_abnormal_amount"]=df["claim_amount"] > threshold

    df.drop(columns=["amt_mean", "amt_std"], inplace=True)

    return df


def apply_dx_proc_mismatch_rule(df: pd.DataFrame) -> pd.DataFrame:

    if "diagnosis_code" not in df.columns or "procedure_code" not in df.columns:
        df["rule_dx_proc_mismatch"] = False
        return df

    diag_tags=df["diagnosis_code"].apply(extract_code_tag)
    proc_tags=df["procedure_code"].apply(extract_code_tag)

    diag_specs=diag_tags.apply(code_tag_to_specialty)
    proc_specs=proc_tags.apply(code_tag_to_specialty)

    mismatch = (
        diag_specs.notna()
        & proc_specs.notna()
        & (diag_specs != proc_specs)
    )

    df["rule_dx_proc_mismatch"] = mismatch

    return df


def apply_wrong_medication_rule(df: pd.DataFrame) -> pd.DataFrame:

    if "medication_code" not in df.columns or "diagnosis_code" not in df.columns:
        df["rule_wrong_medication"] = False
        return df

    med_tags=df["medication_code"].apply(extract_code_tag)
    diag_tags=df["diagnosis_code"].apply(extract_code_tag)

    med_specs=med_tags.apply(code_tag_to_specialty)
    diag_specs=diag_tags.apply(code_tag_to_specialty)

    mismatch=(
        med_specs.notna()
        & diag_specs.notna()
        & (med_specs != diag_specs)
    )

    df["rule_wrong_medication"]=mismatch

    return df


def apply_high_provider_frequency_rule(df: pd.DataFrame) -> pd.DataFrame:

    if "provider_id" not in df.columns or "claim_date" not in df.columns:
        df["rule_high_provider_frequency"] = False
        return df

    grp = (
        df.groupby(["provider_id", "claim_date"])
        .size()
        .rename("claims_per_provider_day")
    )
    df = df.join(grp, on=["provider_id", "claim_date"])

    df["rule_high_provider_frequency"] = (
        df["claims_per_provider_day"] >= high_freq_claim_thresh
    )

    df.drop(columns=["claims_per_provider_day"], inplace=True)

    return df

def apply_all_rules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Initialize rule flags (in case)
    df["rule_duplicate_billing"] = False
    df["rule_abnormal_amount"] = False
    df["rule_dx_proc_mismatch"] = False
    df["rule_wrong_medication"] = False
    df["rule_high_provider_frequency"] = False

    # Apply rules one by one
    df = apply_duplicate_billing_rule(df)
    df = apply_abnormal_amount_rule(df)
    df = apply_dx_proc_mismatch_rule(df)
    df = apply_wrong_medication_rule(df)
    df = apply_high_provider_frequency_rule(df)

    # Combine to overall is_suspicious
    rule_cols = [
        "rule_duplicate_billing",
        "rule_abnormal_amount",
        "rule_dx_proc_mismatch",
        "rule_wrong_medication",
        "rule_high_provider_frequency",
    ]

    df["is_suspicious_rule_based"] = df[rule_cols].any(axis=1)
    df["num_rules_triggered"] = df[rule_cols].sum(axis=1)

    # Build fraud_rules_triggered text
    RULE_LABELS = {
        "rule_duplicate_billing": "Duplicate billing",
        "rule_abnormal_amount": "Abnormal amount",
        "rule_dx_proc_mismatch": "Diagnosis–procedure mismatch",
        "rule_wrong_medication": "Wrong medication",
        "rule_high_provider_frequency": "High provider claim frequency",
    }

    def build_rules_text(row) -> str:
        labels = [
            RULE_LABELS[col]
            for col in rule_cols
            if bool(row.get(col, False))
        ]
        return ";".join(labels)

    df["fraud_rules_triggered"] = df.apply(build_rules_text, axis=1)

    # Optionally combine with existing synthetic labels (if present)
    # Keep original synthetic columns but don't overwrite them.

    # Build a human-readable explanation
    descriptions = {
        "Duplicate billing": "Same patient, provider, date and procedure appear in multiple claims.",
        "Abnormal amount": "Claim amount is abnormally high compared to typical amounts for the specialty.",
        "Diagnosis–procedure mismatch": "Diagnosis and procedure codes are not clinically consistent.",
        "Wrong medication": "Medication code does not match diagnosis/specialty.",
        "High provider claim frequency": "Unusually high number of claims for the provider on a single day.",
    }

    def build_reason(types_str: str) -> str:
        if not types_str:
            return ""
        parts=types_str.split(";")
        exp_list=[descriptions.get(p, p) for p in parts if p]
        return " | ".join(exp_list)

    df["rule_based_fraud_reason"]=df["fraud_rules_triggered"].apply(build_reason)

    # Mark version (useful later if you evolve rules)
    df["rule_engine_version"]="v1"

    return df


def write_results_to_db(df_with_rules: pd.DataFrame):

    conn=sqlite3.connect(db_path)

    # Full table with rules
    df_with_rules.to_sql("claims_with_rules", conn, if_exists="replace", index=False)

    # Only suspicious claims
    suspicious=df_with_rules[df_with_rules["is_suspicious_rule_based"] == True].copy()
    suspicious.to_sql("suspicious_claims", conn, if_exists="replace", index=False)
    conn.close()
    print(f"claims_with_rules rows: {len(df_with_rules)}")
    print(f"suspicious_claims rows: {len(suspicious)}")



def main():
    print("=== Rules engine started ===")
    ensure_db_exists()
    print("Loading claims_enriched from DB...")
    claims_enriched = load_claims_enriched()
    print(f"Rows loaded: {len(claims_enriched)}")
    print("Applying rule-based fraud detection...")
    claims_with_rules = apply_all_rules(claims_enriched)
    print("Writing results back to DB...")
    write_results_to_db(claims_with_rules)
    print("=== Rules engine completed successfully ===")


if __name__ == "__main__":
    main()
