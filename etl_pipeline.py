#!/usr/bin/env python
"""
ETL pipeline for synthetic fraud detection dataset.

Steps:
1. Read raw CSVs:
    - data/raw/providers.csv
    - data/raw/claims.csv

2. Clean & standardize:
    - Parse dates
    - Strip whitespace from string columns
    - Normalize specialty / city / hospital text
    - Remove obvious duplicates

3. Join:
    - Enrich claims with provider details
    - Compute simple provider-level aggregates

4. Load:
    - Write tables to SQLite DB at data/processed/fraud.db
        - providers
        - claims_enriched
"""

import os
import sqlite3

import numpy as np
import pandas as pd




raw_dir = os.path.join("data", "raw")
processed_dir = os.path.join("data", "processed")
db_path = os.path.join(processed_dir, "fraud.db")

providers_csv = os.path.join(raw_dir, "providers.csv")
claims_csv = os.path.join(raw_dir, "claims.csv")



def ensure_dirs():
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)


def read_raw_data():
    """Read providers and claims CSVs."""
    if not os.path.exists(providers_csv):
        raise FileNotFoundError(f"providers.csv not found at {providers_csv}")
    if not os.path.exists(claims_csv):
        raise FileNotFoundError(f"claims.csv not found at {claims_csv}")

    providers = pd.read_csv(providers_csv)
    # parse_dates ensures claim_date becomes datetime
    claims = pd.read_csv(claims_csv, parse_dates=["claim_date"])

    return providers, claims


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace and standardize text columns:
    - strip leading/trailing spaces
    - collapse multiple spaces
    """
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .replace({"nan": np.nan})  # revert "nan" strings back to NaN
        )
    return df


def standardize_providers(providers: pd.DataFrame) -> pd.DataFrame:
    """Apply basic cleaning to providers table."""
    providers = providers.copy()

    providers = clean_strings(providers)

    # Normalize specialty, city, hospital_name (Title Case)
    if "specialty" in providers.columns:
        providers["specialty"] = providers["specialty"].str.title()

    if "city" in providers.columns:
        providers["city"] = providers["city"].str.title()

    if "hospital_name" in providers.columns:
        providers["hospital_name"] = providers["hospital_name"].str.title()

    # Drop exact duplicate rows, if any
    providers = providers.drop_duplicates().reset_index(drop=True)

    return providers


def standardize_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Apply basic cleaning to claims table."""
    claims = claims.copy()

    claims = clean_strings(claims)

    # Normalize specialty if present
    if "specialty" in claims.columns:
        claims["specialty"] = claims["specialty"].str.title()

    # Normalize location fields if present
    if "location_city" in claims.columns:
        claims["location_city"] = claims["location_city"].str.title()
    if "location_hospital" in claims.columns:
        claims["location_hospital"] = claims["location_hospital"].str.title()

    # Ensure claim_amount is numeric
    if "claim_amount" in claims.columns:
        claims["claim_amount"] = pd.to_numeric(claims["claim_amount"], errors="coerce")

    # Remove rows with missing critical IDs
    critical_cols = ["claim_id", "patient_id", "provider_id", "claim_date"]
    claims = claims.dropna(subset=[c for c in critical_cols if c in claims.columns])

    # Drop duplicate claim_ids (keep first)
    if "claim_id" in claims.columns:
        claims = claims.sort_values("claim_id").drop_duplicates(
            subset=["claim_id"], keep="first"
        )

    # Basic sanity: drop negative or zero amounts
    if "claim_amount" in claims.columns:
        claims = claims[claims["claim_amount"] > 0]

    return claims.reset_index(drop=True)


def enrich_claims_with_providers(
    claims: pd.DataFrame, providers: pd.DataFrame
) -> pd.DataFrame:
    """
    Join claims with provider details.

    - Prefer provider's specialty/city/hospital when available.
    - Keep claim-level info as backup if there is any mismatch.
    """

    # Select relevant provider columns for join
    prov_cols = ["provider_id"]
    if "specialty" in providers.columns:
        prov_cols.append("specialty")
    if "hospital_name" in providers.columns:
        prov_cols.append("hospital_name")
    if "city" in providers.columns:
        prov_cols.append("city")
    if "rating" in providers.columns:
        prov_cols.append("rating")

    providers_join = providers[prov_cols].copy()

    merged = claims.merge(
        providers_join,
        on="provider_id",
        how="left",
        suffixes=("", "_prov"),
    )

    # Final specialty:
    # if claim.specialty is missing, use provider.specialty
    if "specialty" in merged.columns and "specialty_prov" in merged.columns:
        merged["specialty_final"] = merged["specialty"].fillna(merged["specialty_prov"])
    elif "specialty_prov" in merged.columns:
        merged["specialty_final"] = merged["specialty_prov"]
    elif "specialty" in merged.columns:
        merged["specialty_final"] = merged["specialty"]
    else:
        merged["specialty_final"] = np.nan

    # Final city/hospital fields: prefer provider-based ones
    if "city_prov" in merged.columns:
        merged["city_final"] = merged["city_prov"]
    elif "location_city" in merged.columns:
        merged["city_final"] = merged["location_city"]
    else:
        merged["city_final"] = np.nan

    if "hospital_name_prov" in merged.columns:
        merged["hospital_final"] = merged["hospital_name_prov"]
    elif "location_hospital" in merged.columns:
        merged["hospital_final"] = merged["location_hospital"]
    else:
        merged["hospital_final"] = np.nan

    # Add claim-level time features
    merged["claim_year"] = merged["claim_date"].dt.year
    merged["claim_month"] = merged["claim_date"].dt.month
    merged["claim_day"] = merged["claim_date"].dt.day
    merged["claim_day_of_week"] = merged["claim_date"].dt.day_name()

    # Rename final columns to simpler names
    merged = merged.rename(
        columns={
            "specialty_final": "specialty_clean",
            "city_final": "city_clean",
            "hospital_final": "hospital_clean",
        }
    )

    # Optional: drop helper columns that are confusing
    drop_cols = [
        col
        for col in ["specialty_prov", "city_prov", "hospital_name_prov"]
        if col in merged.columns
    ]
    merged = merged.drop(columns=drop_cols)

    return merged


def add_provider_aggregates(
    claims_enriched: pd.DataFrame, providers: pd.DataFrame
) -> pd.DataFrame:

    claims = claims_enriched

    # Group by provider_id: total claims, avg claim_amount
    agg = (
        claims.groupby("provider_id")
        .agg(
            provider_total_claims=("claim_id", "count"),
            provider_avg_claim_amount=("claim_amount", "mean"),
        )
        .reset_index()
    )

    # Merge into providers table
    providers_aug = providers.merge(agg, on="provider_id", how="left")

    # Fill NaNs for providers with no claims
    providers_aug["provider_total_claims"] = providers_aug[
        "provider_total_claims"
    ].fillna(0).astype(int)
    providers_aug["provider_avg_claim_amount"] = providers_aug[
        "provider_avg_claim_amount"
    ].fillna(0.0)

    # Also merge back into claims_enriched for convenience
    claims_enriched = claims_enriched.merge(
        agg, on="provider_id", how="left", suffixes=("", "_agg")
    )

    return claims_enriched, providers_aug


def load_to_sqlite(providers: pd.DataFrame, claims_enriched: pd.DataFrame):
    """Write tables to SQLite database."""
    conn = sqlite3.connect(db_path)

    # You can tune if_exists behavior as needed (replace/append)
    providers.to_sql("providers", conn, if_exists="replace", index=False)
    claims_enriched.to_sql("claims_enriched", conn, if_exists="replace", index=False)

    conn.close()



def main():
    print("=== ETL pipeline started ===")
    ensure_dirs()

    # 1. Read raw CSVs
    print("Reading raw CSV files...")
    providers_raw, claims_raw = read_raw_data()

    # 2. Clean & standardize
    print("Cleaning providers...")
    providers_clean = standardize_providers(providers_raw)

    print("Cleaning claims...")
    claims_clean = standardize_claims(claims_raw)

    # 3. Join & enrich
    print("Joining claims with provider details...")
    claims_enriched = enrich_claims_with_providers(claims_clean, providers_clean)

    print("Adding provider-level aggregates...")
    claims_enriched, providers_aug = add_provider_aggregates(
        claims_enriched, providers_clean
    )

    # 4. Load into SQLite
    print(f"Writing to SQLite DB at {db_path} ...")
    load_to_sqlite(providers_aug, claims_enriched)

    print("=== ETL pipeline completed successfully ===")
    print(f"Providers rows: {len(providers_aug)}")
    print(f"Claims_enriched rows: {len(claims_enriched)}")


if __name__ == "__main__":
    main()
