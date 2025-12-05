#!/usr/bin/env python
"""
Query engine for suspicious claims RAG index.

Improvements:
- Multiple specialties in one query (e.g. "cardio and onco")
- Smarter specialty detection (handles "cardio", "ortho", etc.)
- Richer date parsing:
    - "last month", "this month", "last 3 months", "last year"
    - explicit year like 2023 / 2024
    - month names like "March 2024", "in July", "July"
    - explicit dates like "2024-03-15", "15-03-2024", "15/03/2024", "15 March 2024"
- Semantic query expansion:
    - Includes parsed filters (specialties, date range, fraud types)
    - Adds fraud-related and clinical synonyms to help local embeddings
"""

import os
import re
import sqlite3
import calendar
from dataclasses import dataclass, asdict
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict, Any
import chromadb
from chromadb.config import Settings
import pandas as pd
from sentence_transformers import SentenceTransformer



processed_dir = os.path.join("data", "processed")
db_path = os.path.join(processed_dir, "fraud.db")

vector_db_dir = os.path.join("vector_store", "claims_index")
collection_name = "suspicious_claims"

embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

supp_specialties = [
    "Cardiology",
    "Oncology",
    "Orthopedics",
    "Neurology",
    "Pediatrics",
]

# Specialty alias mapping for smarter detection
special_alias = {
    "cardio":"Cardiology",
    "heart":"Cardiology",
    "oncology":"Oncology",
    "onco":"Oncology",
    "cancer":"Oncology",
    "ortho":"Orthopedics",
    "orthopedics":"Orthopedics",
    "neuro":"Neurology",
    "brain":"Neurology",
    "peds":"Pediatrics",
    "pediatric":"Pediatrics",
    "pediatrics":"Pediatrics",
}

# Map keywords/phrases in query to fraud rule labels
fraud_type_keywords = {
    # Duplicate billing
    "duplicate":"Duplicate billing",
    "double billing":"Duplicate billing",
    "duplicates":"Duplicate billing",
    "duplication":"Duplicate billing",
    "same claim twice":"Duplicate billing",
    "billed twice":"Duplicate billing",

    # Abnormal amount / outliers
    "abnormal":"Abnormal amount",
    "outlier":"Abnormal amount",
    "outliers":"Abnormal amount",
    "too high":"Abnormal amount",
    "very high":"Abnormal amount",
    "unusually high":"Abnormal amount",
    "excessive amount":"Abnormal amount",
    "overcharged":"Abnormal amount",
    "over charge":"Abnormal amount",
    "over billing":"Abnormal amount",

    # Diagnosis–procedure mismatch (disease vs treatment)
    "mismatch":"Diagnosis–procedure mismatch",
    "inconsistent diagnosis":"Diagnosis–procedure mismatch",
    "wrong procedure":"Diagnosis–procedure mismatch",
    "incorrect procedure":"Diagnosis–procedure mismatch",
    "incorrect medical procedure":"Diagnosis–procedure mismatch",
    "treatment not appropriate":"Diagnosis–procedure mismatch",
    "treatment not appropriate for condition":"Diagnosis–procedure mismatch",
    "inappropriate treatment":"Diagnosis–procedure mismatch",
    "treatment does not match diagnosis":"Diagnosis–procedure mismatch",
    "disease vs treatment mismatch":"Diagnosis–procedure mismatch",
    "clinical inconsistency":"Diagnosis–procedure mismatch",
    "wrong therapy":"Diagnosis–procedure mismatch",
    "therapy not appropriate":"Diagnosis–procedure mismatch",

    # Wrong medication (drug vs disease)
    "medication":"Wrong medication",
    "drug":"Wrong medication",
    "wrong drug":"Wrong medication",
    "wrong medication":"Wrong medication",
    "inappropriate medication":"Wrong medication",
    "medication mismatch":"Wrong medication",
    "drug does not match diagnosis":"Wrong medication",
    "incorrect medicine":"Wrong medication",
    "incorrect medication":"Wrong medication",
    "wrong medicine":"Wrong medication",

    # High provider claim frequency
    "high frequency":"High provider claim frequency",
    "too many":"High provider claim frequency",
    "suspicious volume":"High provider claim frequency",
    "too many claims":"High provider claim frequency",
    "unusually many claims":"High provider claim frequency",
    "high volume of claims":"High provider claim frequency",
}


@dataclass
class QueryFilters:
    specialties: Optional[List[str]]=None   # NOTE: supports multiple
    start_date: Optional[date]=None
    end_date: Optional[date]=None
    fraud_types: Optional[List[str]]=None


@dataclass
class QueryResultItem:
    claim_id:str
    score:float
    summary:str
    metadata:Dict[str, Any]
    claim_row:Dict[str, Any]


@dataclass
class QueryResponse:
    query:str
    filters:Dict[str, Any]
    total_suspicious:int
    filtered_count:int
    total_amount_filtered:float
    top_k:int
    results:List[QueryResultItem]


_embedding_model:Optional[SentenceTransformer]=None
_chroma_collection=None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        print(f"[query_engine] Loading embedding model: {embedding_model_name} ...")
        _embedding_model = SentenceTransformer(embedding_model_name)
    return _embedding_model


def get_chroma_collection():
    global _chroma_collection
    if _chroma_collection is None:
        os.makedirs(vector_db_dir, exist_ok=True)
        client = chromadb.PersistentClient(
            path=vector_db_dir,
            settings=Settings(
                anonymized_telemetry=False
            ),
        )
        _chroma_collection = client.get_collection(name=collection_name)
    return _chroma_collection



def ensure_db_exists():
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite DB not found at: {db_path}")


def load_suspicious_claims_df() -> pd.DataFrame:
    conn=sqlite3.connect(db_path)
    df=pd.read_sql("SELECT * FROM suspicious_claims", conn)
    conn.close()

    if "claim_date" in df.columns:
        df["claim_date"] = pd.to_datetime(df["claim_date"])
    return df


def detect_specialties_from_query(q: str) -> List[str]:
    lower_q = q.lower()
    found = set()

    # Exact specialty names
    for spec in supp_specialties:
        if spec.lower() in lower_q:
            found.add(spec)

    # Alias-based detection
    for alias, spec in special_alias.items():
        if alias in lower_q:
            found.add(spec)

    return sorted(found)


def parse_relative_months(lower_q: str, today: date) -> (Optional[date], Optional[date]):

    m=re.search(r"last\s+(\d+)\s+months?", lower_q)
    if m:
        months=int(m.group(1))
        # Approximate using 30 days per month
        end=today
        start=today - timedelta(days=30 * months)
        return start, end
    return None, None


def parse_month_name_range(lower_q: str, today: date) -> (Optional[date], Optional[date]):

    month_names = [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    ]
    month_pattern = r"\b(" + "|".join(month_names) + r")\b"

    m = re.search(month_pattern+r"(?:\s+(\d{4}))?", lower_q, re.IGNORECASE)
    if m:
        month_name=m.group(1).lower()
        year_str=m.group(2)
        month_idx=month_names.index(month_name) + 1

        if year_str:
            year=int(year_str)
        else:
            year=today.year

        start=date(year, month_idx, 1)
        last_day=calendar.monthrange(year, month_idx)[1]
        end=date(year, month_idx, last_day)
        return start, end

    return None, None


def parse_single_date(lower_q: str) -> Optional[date]:

    # ISO format: YYYY-MM-DD
    m = re.search(r"\b(20[0-9]{2})-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])\b", lower_q)
    if m:
        y, mo, d=int(m.group(1)), int(m.group(2)), int(m.group(3))
        return date(y, mo, d)

    # DD-MM-YYYY or DD/MM/YYYY
    m = re.search(
        r"\b(0?[1-9]|[12][0-9]|3[01])[-/](0?[1-9]|1[0-2])[-/](20[0-9]{2})\b",
        lower_q,
    )
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return date(y, mo, d)

    # "15 March 2024"
    month_names = [
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    ]
    month_pattern = r"(" + "|".join(month_names) + r")"
    m = re.search(
        r"\b(0?[1-9]|[12][0-9]|3[01])\s+" + month_pattern + r"\s+(20[0-9]{2})\b",
        lower_q,
        re.IGNORECASE,
    )
    if m:
        d=int(m.group(1))
        month_name=m.group(2).lower()
        y=int(m.group(3))
        mo=month_names.index(month_name) + 1
        return date(y, mo, d)

    return None


def parse_date_range_from_query(q: str) -> (Optional[date], Optional[date]):

    today=date.today()
    lower_q=q.lower()

    # Explicit single date first (highest precision)
    single=parse_single_date(lower_q)
    if single:
        return single, single

    # Month name with optional year
    start,end=parse_month_name_range(lower_q, today)
    if start and end:
        return start, end

    # Last X months
    start, end=parse_relative_months(lower_q, today)
    if start and end:
        return start, end

    # Last month
    if "last month" in lower_q:
        first_this_month=today.replace(day=1)
        last_month_end=first_this_month - timedelta(days=1)
        last_month_start=last_month_end.replace(day=1)
        return last_month_start, last_month_end

    # This month
    if "this month" in lower_q or "current month" in lower_q:
        start=today.replace(day=1)
        end=today
        return start, end

    # Last year
    if "last year" in lower_q:
        year = today.year - 1
        start = date(year, 1, 1)
        end = date(year, 12, 31)
        return start, end

    # Explicit year like 2023 or 2024
    m = re.search(r"\b(20[2-9][0-9])\b", q)  # crude: matches 2020-2099
    if m:
        year = int(m.group(1))
        start = date(year, 1, 1)
        end = date(year, 12, 31)
        return start, end

    # If no match, return None -> no date filter
    return None, None


def detect_fraud_types_from_query(q: str) -> List[str]:

    lower_q = q.lower()
    detected = set()
    for kw, label in fraud_type_keywords.items():
        if kw in lower_q:
            detected.add(label)
    return sorted(list(detected))


def parse_filters(user_query: str) -> QueryFilters:
    specialties = detect_specialties_from_query(user_query)
    start_date, end_date = parse_date_range_from_query(user_query)
    fraud_types = detect_fraud_types_from_query(user_query)
    if not fraud_types:
        fraud_types = None
    if not specialties:
        specialties = None

    return QueryFilters(
        specialties=specialties,
        start_date=start_date,
        end_date=end_date,
        fraud_types=fraud_types,
    )


def apply_filters_to_df(df: pd.DataFrame, filters: QueryFilters) -> pd.DataFrame:
    filtered = df.copy()

    # Specialty filter (now supports multiple)
    if filters.specialties:
        spec_col = "specialty_clean" if "specialty_clean" in filtered.columns else "specialty"
        if spec_col in filtered.columns:
            allowed = [s.lower() for s in filters.specialties]
            filtered = filtered[
                filtered[spec_col].astype(str).str.lower().isin(allowed)
            ]

    # Date range filter
    if (filters.start_date or filters.end_date) and "claim_date" in filtered.columns:
        if filters.start_date:
            filtered=filtered[filtered["claim_date"].dt.date >= filters.start_date]
        if filters.end_date:
            filtered=filtered[filtered["claim_date"].dt.date <= filters.end_date]

    # Fraud type filter: `fraud_rules_triggered` contains a semicolon-separated list
    if filters.fraud_types and "fraud_rules_triggered" in filtered.columns:
        ft_mask=False
        for ft in filters.fraud_types:
            ft_mask=ft_mask | filtered["fraud_rules_triggered"].str.contains(ft, na=False)
        filtered=filtered[ft_mask]

    return filtered


def build_semantic_query(user_query: str, filters: QueryFilters) -> str:

    parts=[user_query.strip()]

    # Explicit filters
    f = filters
    filter_bits=[]
    if f.specialties:
        filter_bits.append(f"specialties={f.specialties}")
    if f.start_date and f.end_date:
        filter_bits.append(f"date_range={f.start_date.isoformat()} to {f.end_date.isoformat()}")
    elif f.start_date:
        filter_bits.append(f"start_date>={f.start_date.isoformat()}")
    elif f.end_date:
        filter_bits.append(f"end_date<={f.end_date.isoformat()}")
    if f.fraud_types:
        filter_bits.append(f"fraud_types={f.fraud_types}")

    if filter_bits:
        parts.append("Filters: " + "; ".join(filter_bits) + ".")

    # Add generic + clinical fraud-related concepts to guide semantic search
    extra_terms = [
        # generic
        "suspicious",
        "fraud",
        "anomaly",
        "outlier",

        # duplicate billing
        "duplicate billing",
        "double billing",
        "same claim twice",

        # abnormal amounts
        "abnormal amount",
        "excessive amount",
        "overcharged",
        "unusually high claim",

        # mismatch in disease vs treatment
        "diagnosis procedure mismatch",
        "disease vs treatment mismatch",
        "treatment not appropriate for condition",
        "inappropriate treatment",
        "incorrect medical procedure",
        "clinical inconsistency",
        "wrong therapy",

        # wrong medication
        "wrong medication",
        "wrong drug",
        "inappropriate medication",
        "medication mismatch",
        "drug does not match diagnosis",

        # high frequency
        "high provider claim frequency",
        "unusually many claims",
        "suspicious volume of claims",
    ]
    parts.append("Related terms: " + ", ".join(extra_terms) + ".")

    return " ".join(parts)


def compute_query_embedding(text:str):
    model = get_embedding_model()
    emb = model.encode([text], convert_to_numpy=True, show_progress_bar=False)
    return emb[0].tolist()


def build_fallback_summary_from_row(row: Dict[str, Any]) -> str:

    date_str=""
    if "claim_date" in row and row["claim_date"]:
        date_str = str(row["claim_date"])[:10]

    specialty=row.get("specialty_clean") or row.get("specialty") or "Unknown specialty"
    provider=row.get("provider_id", "Unknown provider")
    amount=row.get("claim_amount", "Unknown amount")
    rules=row.get("fraud_rules_triggered", "") or "No specific fraud rules listed"

    return (
        f"Claim {row.get('claim_id')} on {date_str} in {specialty} by provider {provider} "
        f"for amount ₹{amount} was flagged due to: {rules}."
    )




def query_suspicious_claims(
    user_query: str,
    top_k: int = 10,
    overfetch_multiplier: int = 5,
) -> QueryResponse:

    ensure_db_exists()

    # 1. Parse filters
    filters=parse_filters(user_query)

    # 2. Load suspicious_claims
    df_all=load_suspicious_claims_df()
    total_suspicious=len(df_all)

    # 3. Apply filters
    filtered_df=apply_filters_to_df(df_all, filters)
    filtered_count=len(filtered_df)

    # STRICT behavior: if filters produce no rows, don't fall back to "all"
    if filtered_count==0:
        candidate_df=filtered_df  # empty
        candidate_ids_set=set()
    else:
        candidate_df=filtered_df
        candidate_ids_set=set(filtered_df["claim_id"].astype(str).tolist())

    total_amount_filtered=float(candidate_df["claim_amount"].sum()) if "claim_amount" in candidate_df.columns and not candidate_df.empty else 0.0

    # 4. Build expanded semantic query and compute embedding
    semantic_query=build_semantic_query(user_query, filters)
    query_emb=compute_query_embedding(semantic_query)

    # 5. Retrieve from Chroma
    collection=get_chroma_collection()

    total_docs_in_collection=collection.count()
    n_results=min(total_docs_in_collection, max(top_k * overfetch_multiplier, top_k))

    chroma_res = collection.query(
        query_embeddings=[query_emb],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids=chroma_res.get("ids", [[]])[0]
    docs=chroma_res.get("documents", [[]])[0]
    metas=chroma_res.get("metadatas", [[]])[0]
    distances=chroma_res.get("distances", [[]])[0]  # smaller distance => more similar

    # 6. Filter retrieved docs by candidate_ids_set & sort by distance
    results_items: List[QueryResultItem] = []

    id_to_row = {str(row["claim_id"]): row for _, row in candidate_df.iterrows()}

    for cid, doc, meta, dist in zip(ids, docs, metas, distances):
        if cid not in candidate_ids_set:
            continue
        row = id_to_row.get(cid)
        if row is None:
            continue

        # Convert distance to a similarity-like score in [0, 1] (roughly)
        score = float(max(0.0, 1.0 - dist)) if dist is not None else 0.0

        results_items.append(
            QueryResultItem(
                claim_id=str(cid),
                score=score,
                summary=doc,
                metadata=meta,
                claim_row=row.to_dict(),
            )
        )

        if len(results_items) >= top_k:
            break

    # 7a. Top-up behavior:
    # If we got some results, but fewer than top_k, and there are more
    # filtered candidates, we fill the remaining slots using filtered_df
    # (ordered by date/amount) to always show up to top_k when possible.
    if (
        0 < len(results_items) < top_k
        and filtered_count > len(results_items)
        and not candidate_df.empty
    ):
        already_ids = {item.claim_id for item in results_items}

        fallback_df = candidate_df[
            ~candidate_df["claim_id"].astype(str).isin(already_ids)
        ].copy()

        if not fallback_df.empty:
            # Simple ordering heuristic: newest first, then highest amount
            if "claim_date" in fallback_df.columns:
                if "claim_amount" in fallback_df.columns:
                    fallback_df = fallback_df.sort_values(
                        by=["claim_date", "claim_amount"],
                        ascending=[False, False],
                    )
                else:
                    fallback_df = fallback_df.sort_values(
                        by=["claim_date"], ascending=False
                    )
            elif "claim_amount" in fallback_df.columns:
                fallback_df = fallback_df.sort_values(
                    by=["claim_amount"], ascending=False
                )

            # Only need to top up the difference
            needed = top_k - len(results_items)
            fallback_df = fallback_df.head(needed)

            for _, row in fallback_df.iterrows():
                row_dict = row.to_dict()
                summary = build_fallback_summary_from_row(row_dict)
                results_items.append(
                    QueryResultItem(
                        claim_id=str(row_dict.get("claim_id")),
                        score=0.5,  # neutral dummy score for fallback
                        summary=summary,
                        metadata={},
                        claim_row=row_dict,
                    )
                )

    # 7b. Fallback: if RAG returned nothing but filters matched rows,
    #    use filtered rows directly (no vector search at all).
    if not results_items and filtered_count > 0 and not candidate_df.empty:
        fallback_df = candidate_df.copy()

        # Simple ordering heuristic: newest first, then highest amount
        if "claim_date" in fallback_df.columns:
            if "claim_amount" in fallback_df.columns:
                fallback_df=fallback_df.sort_values(
                    by=["claim_date", "claim_amount"],
                    ascending=[False, False],
                )
            else:
                fallback_df=fallback_df.sort_values(by=["claim_date"], ascending=False)
        elif "claim_amount" in fallback_df.columns:
            fallback_df = fallback_df.sort_values(by=["claim_amount"], ascending=False)

        fallback_df = fallback_df.head(top_k)

        for _, row in fallback_df.iterrows():
            row_dict = row.to_dict()
            summary = build_fallback_summary_from_row(row_dict)
            results_items.append(
                QueryResultItem(
                    claim_id=str(row_dict.get("claim_id")),
                    score=0.5,  # neutral dummy score
                    summary=summary,
                    metadata={},
                    claim_row=row_dict,
                )
            )

    response = QueryResponse(
        query=user_query,
        filters=asdict(filters),
        total_suspicious=total_suspicious,
        filtered_count=filtered_count,
        total_amount_filtered=total_amount_filtered,
        top_k=len(results_items),
        results=results_items,
    )

    return response



def _format_result_for_print(res: QueryResponse) -> str:
    lines = []
    lines.append("=== Query Engine Result ===")
    lines.append(f"Query: {res.query}")
    lines.append(f"Parsed filters: {res.filters}")
    lines.append(f"Total suspicious in DB: {res.total_suspicious}")
    lines.append(f"Filtered candidates: {res.filtered_count}")
    lines.append(f"Total amount (filtered): {res.total_amount_filtered:.2f}")
    lines.append(f"Top-k returned: {res.top_k}")
    lines.append("")

    for i, item in enumerate(res.results, start=1):
        row=item.claim_row
        date_str=""
        if "claim_date" in row and row["claim_date"]:
            date_str = str(row["claim_date"])[:10]

        lines.append(f"[{i}] Claim ID: {item.claim_id}")
        lines.append(f"    Score: {item.score:.4f}")
        lines.append(f"    Date: {date_str}")
        lines.append(f"    Specialty: {row.get('specialty_clean') or row.get('specialty')}")
        lines.append(f"    Provider: {row.get('provider_id')}  Amount: {row.get('claim_amount')}")
        lines.append(f"    Rules: {row.get('fraud_rules_triggered')}")
        lines.append(f"    Summary: {item.summary}")
        lines.append("")

    if not res.results:
        lines.append("No matching suspicious claims found.")

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser=argparse.ArgumentParser(description="Query suspicious claims RAG index.")
    parser.add_argument(
        "query",
        type=str,
        nargs="*",
        help="User query, e.g. 'Show me suspicious claims in cardio and onco in January 2024'",
    )
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to return.")
    args=parser.parse_args()

    if not args.query:
        user_query="Show me suspicious claims in July 2024"
    else:
        user_query=" ".join(args.query)

    resp = query_suspicious_claims(user_query=user_query, top_k=args.top_k)
    print(_format_result_for_print(resp))
