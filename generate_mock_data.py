#!/usr/bin/env python
"""
Generate synthetic healthcare claims and provider data with injected fraud patterns.

Outputs:
    data/raw/providers.csv
    data/raw/claims.csv
"""

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd




random_seed=42
num_providers=120
num_base_claims=2800       # base "normal" claims
num_patients=1000

output_dir=os.path.join("data", "raw")

# Fractions of claims to corrupt with each fraud type
fraud_rate_abnormal_amt=0.04
fraud_rate_dx_proc_mismatch=0.03
fraud_rate_wrong_med=0.03
num_dup_grps=60          # how many duplicate-billing groups to create
num_high_freq_providers=5        # providers with high same-day claim volume

date_start=datetime(2024, 1, 1)
date_end=datetime(2024, 12, 31)



SPECIALTIES = {
    "Cardiology": {
        "diagnosis_codes": ["DX_CARD_1", "DX_CARD_2", "DX_CARD_3"],
        "procedure_codes": ["PR_CARD_1", "PR_CARD_2", "PR_CARD_3"],
        "medication_codes": ["MED_CARD_1", "MED_CARD_2"],
        "amount_mean": 20000,
        "amount_std": 5000,
    },
    "Oncology": {
        "diagnosis_codes": ["DX_ONC_1", "DX_ONC_2", "DX_ONC_3"],
        "procedure_codes": ["PR_ONC_1", "PR_ONC_2", "PR_ONC_3"],
        "medication_codes": ["MED_ONC_1", "MED_ONC_2"],
        "amount_mean": 50000,
        "amount_std": 15000,
    },
    "Orthopedics": {
        "diagnosis_codes": ["DX_ORTHO_1", "DX_ORTHO_2", "DX_ORTHO_3"],
        "procedure_codes": ["PR_ORTHO_1", "PR_ORTHO_2", "PR_ORTHO_3"],
        "medication_codes": ["MED_ORTHO_1", "MED_ORTHO_2"],
        "amount_mean": 30000,
        "amount_std": 8000,
    },
    "Neurology": {
        "diagnosis_codes": ["DX_NEURO_1", "DX_NEURO_2", "DX_NEURO_3"],
        "procedure_codes": ["PR_NEURO_1", "PR_NEURO_2", "PR_NEURO_3"],
        "medication_codes": ["MED_NEURO_1", "MED_NEURO_2"],
        "amount_mean": 40000,
        "amount_std": 10000,
    },
    "Pediatrics": {
        "diagnosis_codes": ["DX_PED_1", "DX_PED_2", "DX_PED_3"],
        "procedure_codes": ["PR_PED_1", "PR_PED_2", "PR_PED_3"],
        "medication_codes": ["MED_PED_1", "MED_PED_2"],
        "amount_mean": 15000,
        "amount_std": 4000,
    },
}

CITIES=["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune"]
HOSPITAL_PREFIXES=["City", "Global", "Care", "Metro", "Sunrise", "Prime"]



def set_seed(seed: int = random_seed):
    random.seed(seed)
    np.random.seed(seed)


def random_date(start: datetime, end: datetime) -> datetime:
    delta_days = (end - start).days
    offset = random.randint(0, delta_days)
    return start + timedelta(days=offset)


def ensure_output_dir(path: str):
    os.makedirs(path, exist_ok=True)




def generate_providers(num_providers: int) -> pd.DataFrame:
    rows = []

    specialty_list = list(SPECIALTIES.keys())

    for i in range(1, num_providers + 1):
        provider_id = f"P{i:04d}"
        specialty = random.choice(specialty_list)
        city = random.choice(CITIES)
        hospital_name = f"{random.choice(HOSPITAL_PREFIXES)} {specialty} Center"
        provider_name = f"Dr. Provider_{i:03d}"
        rating = round(random.uniform(2.5, 5.0), 1)

        rows.append(
            {
                "provider_id": provider_id,
                "provider_name": provider_name,
                "specialty": specialty,
                "hospital_name": hospital_name,
                "city": city,
                "rating": rating,
            }
        )

    return pd.DataFrame(rows)



def generate_base_claims(
    num_claims: int,
    providers_df: pd.DataFrame,
    num_patients: int,
) -> pd.DataFrame:
    rows = []
    provider_ids = providers_df["provider_id"].tolist()
    provider_specialty_map = providers_df.set_index("provider_id")["specialty"].to_dict()

    patient_ids = [f"PAT{i:05d}" for i in range(1, num_patients + 1)]

    claim_counter = 1

    for _ in range(num_claims):
        provider_id=random.choice(provider_ids)
        specialty=provider_specialty_map[provider_id]

        spec_info=SPECIALTIES[specialty]
        diagnosis_code=random.choice(spec_info["diagnosis_codes"])
        procedure_code=random.choice(spec_info["procedure_codes"])
        medication_code=random.choice(spec_info["medication_codes"])

        claim_date=random_date(date_start, date_end)
        patient_id=random.choice(patient_ids)

        amount=np.random.normal(
            loc=spec_info["amount_mean"],
            scale=spec_info["amount_std"]
        )
        amount=max(2000, round(amount, -2))  # ensure positive and rounded

        claim_id=f"C{claim_counter:06d}"
        claim_counter+=1

        rows.append(
            {
                "claim_id": claim_id,
                "patient_id": patient_id,
                "provider_id": provider_id,
                "claim_date": claim_date.date().isoformat(),
                "specialty": specialty,
                "diagnosis_code": diagnosis_code,
                "procedure_code": procedure_code,
                "medication_code": medication_code,
                "claim_amount": amount,
                "location_city": providers_df.loc[
                    providers_df["provider_id"] == provider_id, "city"
                ].values[0],
                "location_hospital": providers_df.loc[
                    providers_df["provider_id"] == provider_id, "hospital_name"
                ].values[0],
                "is_fraud": 0,
                "fraud_types": "",
            }
        )

    return pd.DataFrame(rows)



def _append_fraud_label(current: str, label: str) -> str:
    if not current:
        return label
    if label in current.split(";"):
        return current  # avoid duplicate label
    return current + ";" + label


def inject_abnormal_amount_fraud(claims_df: pd.DataFrame) -> pd.DataFrame:
    n=int(len(claims_df) * fraud_rate_abnormal_amt)
    indices=np.random.choice(claims_df.index, size=n, replace=False)

    for idx in indices:
        factor=random.uniform(3.0, 5.0)
        original=claims_df.at[idx, "claim_amount"]
        new_amount=round(original * factor, -2)

        claims_df.at[idx, "claim_amount"]=new_amount
        claims_df.at[idx, "is_fraud"]=1
        claims_df.at[idx, "fraud_types"] = _append_fraud_label(
            claims_df.at[idx, "fraud_types"], "Abnormal amount"
        )

    return claims_df


def inject_dx_proc_mismatch_fraud(claims_df: pd.DataFrame) -> pd.DataFrame:

    n=int(len(claims_df) * fraud_rate_dx_proc_mismatch)
    indices=np.random.choice(claims_df.index, size=n, replace=False)

    all_specialties=list(SPECIALTIES.keys())

    for idx in indices:
        original_specialty=claims_df.at[idx, "specialty"]
        other_specialties=[s for s in all_specialties if s != original_specialty]
        if not other_specialties:
            continue

        # Choose a foreign specialty's procedure code
        foreign_spec=random.choice(other_specialties)
        foreign_proc=random.choice(SPECIALTIES[foreign_spec]["procedure_codes"])

        claims_df.at[idx, "procedure_code"]=foreign_proc
        claims_df.at[idx, "is_fraud"]=1
        claims_df.at[idx, "fraud_types"]= _append_fraud_label(
            claims_df.at[idx, "fraud_types"], "Diagnosis–procedure mismatch"
        )

    return claims_df


def inject_wrong_medication_fraud(claims_df: pd.DataFrame) -> pd.DataFrame:

    n = int(len(claims_df) * fraud_rate_wrong_med)
    indices = np.random.choice(claims_df.index, size=n, replace=False)

    all_specialties=list(SPECIALTIES.keys())

    for idx in indices:
        original_specialty=claims_df.at[idx, "specialty"]
        other_specialties=[s for s in all_specialties if s != original_specialty]
        if not other_specialties:
            continue

        foreign_spec=random.choice(other_specialties)
        foreign_med=random.choice(SPECIALTIES[foreign_spec]["medication_codes"])

        claims_df.at[idx, "medication_code"]=foreign_med
        claims_df.at[idx, "is_fraud"]=1
        claims_df.at[idx, "fraud_types"]=_append_fraud_label(
            claims_df.at[idx, "fraud_types"], "Wrong medication"
        )

    return claims_df


def inject_duplicate_billing_fraud(claims_df: pd.DataFrame) -> pd.DataFrame:

    if num_dup_grps <= 0:
        return claims_df

    base_indices=np.random.choice(
        claims_df.index, size=min(num_dup_grps, len(claims_df)), replace=False
    )

    duplicate_rows = []
    claim_counter_start=claims_df["claim_id"].str[1:].astype(int).max() + 1

    counter=claim_counter_start

    for idx in base_indices:
        original_row=claims_df.loc[idx].copy()

        # create 1–2 duplicates
        num_dups_for_this=random.choice([1, 2])

        for _ in range(num_dups_for_this):
            new_row=original_row.copy()
            new_row["claim_id"]=f"C{counter:06d}"
            counter += 1

            # Small noise in amount (+/- 10%)
            original_amount=new_row["claim_amount"]
            noise_factor=random.uniform(0.9, 1.1)
            new_row["claim_amount"]=round(original_amount * noise_factor, -2)

            # mark as fraud
            new_row["is_fraud"]=1
            new_row["fraud_types"]=_append_fraud_label(
                str(new_row.get("fraud_types", "")), "Duplicate billing"
            )

            duplicate_rows.append(new_row)

        # Also mark original as fraudulent (optional, but realistic)
        claims_df.at[idx, "is_fraud"]=1
        claims_df.at[idx, "fraud_types"]= _append_fraud_label(
            claims_df.at[idx, "fraud_types"], "Duplicate billing"
        )

    if duplicate_rows:
        dups_df = pd.DataFrame(duplicate_rows)
        claims_df = pd.concat([claims_df, dups_df], ignore_index=True)

    return claims_df


def inject_high_frequency_fraud(claims_df: pd.DataFrame, providers_df: pd.DataFrame) -> pd.DataFrame:

    providers_sample=providers_df.sample(
        min(num_high_freq_providers, len(providers_df)), random_state=random_seed
    )

    patient_ids=claims_df["patient_id"].unique().tolist()
    new_rows = []

    claim_counter_start=claims_df["claim_id"].str[1:].astype(int).max() + 1
    counter=claim_counter_start

    for _, prov in providers_sample.iterrows():
        provider_id=prov["provider_id"]
        specialty=prov["specialty"]

        spec_info = SPECIALTIES[specialty]

        # Choose a single date where all extra claims will be clustered
        freq_date = random_date(date_start, date_end).date().isoformat()

        # create 15–30 extra claims for this provider on that date
        num_extra_claims = random.randint(15, 30)

        for _ in range(num_extra_claims):
            diagnosis_code = random.choice(spec_info["diagnosis_codes"])
            procedure_code = random.choice(spec_info["procedure_codes"])
            medication_code = random.choice(spec_info["medication_codes"])
            patient_id = random.choice(patient_ids)

            amount = np.random.normal(
                loc=spec_info["amount_mean"],
                scale=spec_info["amount_std"]
            )
            amount = max(2000, round(amount, -2))

            new_rows.append(
                {
                    "claim_id": f"C{counter:06d}",
                    "patient_id": patient_id,
                    "provider_id": provider_id,
                    "claim_date": freq_date,
                    "specialty": specialty,
                    "diagnosis_code": diagnosis_code,
                    "procedure_code": procedure_code,
                    "medication_code": medication_code,
                    "claim_amount": amount,
                    "location_city": prov["city"],
                    "location_hospital": prov["hospital_name"],
                    "is_fraud": 1,
                    "fraud_types": "High provider claim frequency",
                }
            )
            counter += 1

    if new_rows:
        extra_df = pd.DataFrame(new_rows)
        claims_df = pd.concat([claims_df, extra_df], ignore_index=True)

    return claims_df


def add_fraud_reason_column(claims_df: pd.DataFrame) -> pd.DataFrame:
    """Create a human-readable fraud_reason text from fraud_types."""
    descriptions = {
        "Abnormal amount": "Claim amount is abnormally high compared to typical amounts for the specialty.",
        "Diagnosis–procedure mismatch": "Diagnosis and procedure codes are not clinically consistent.",
        "Wrong medication": "Medication code does not match diagnosis/specialty.",
        "Duplicate billing": "Same patient, provider, date and procedure appear in multiple claims.",
        "High provider claim frequency": "Unusually high number of claims for the provider on a single day.",
    }

    def build_reason(types_str: str) -> str:
        if not types_str:
            return ""
        types = types_str.split(";")
        parts = [descriptions.get(t, t) for t in types]
        return " | ".join(parts)

    claims_df["fraud_reason"] = claims_df["fraud_types"].apply(build_reason)
    return claims_df


# ----------------------------
# Main pipeline
# ----------------------------

def main():
    set_seed()

    ensure_output_dir(output_dir)

    # 1. Generate providers
    providers_df = generate_providers(num_providers)

    # 2. Generate mostly clean base claims
    claims_df = generate_base_claims(num_base_claims, providers_df, num_patients)

    # 3. Inject fraud patterns
    claims_df = inject_abnormal_amount_fraud(claims_df)
    claims_df = inject_dx_proc_mismatch_fraud(claims_df)
    claims_df = inject_wrong_medication_fraud(claims_df)
    claims_df = inject_duplicate_billing_fraud(claims_df)
    claims_df = inject_high_frequency_fraud(claims_df, providers_df)

    # 4. Add fraud_reason text
    claims_df = add_fraud_reason_column(claims_df)

    # 5. Shuffle rows (so fraud cases are mixed)
    claims_df = claims_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    # 6. Save to CSV
    providers_path = os.path.join(output_dir, "providers.csv")
    claims_path = os.path.join(output_dir, "claims.csv")

    providers_df.to_csv(providers_path, index=False)
    claims_df.to_csv(claims_path, index=False)

    total = len(claims_df)
    fraud_total = int(claims_df["is_fraud"].sum())
    print(f"Saved providers to {providers_path}")
    print(f"Saved claims to {claims_path}")
    print(f"Total claims: {total}, Fraudulent claims: {fraud_total} "
          f"({fraud_total / total:.1%})")


if __name__ == "__main__":
    main()
