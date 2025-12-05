#!/usr/bin/env python
"""
Build RAG index for suspicious claims using a local embedding model.

Reads:
    data/processed/fraud.db
        - suspicious_claims

Does:
    - Build natural language summaries per claim
    - Compute embeddings with SentenceTransformer (all-MiniLM-L6-v2)
    - Upsert into Chroma vector DB at ./vector_store/claims_index

"""

import os
import sqlite3
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import pandas as pd

processed_dir = os.path.join("data", "processed")
db_path = os.path.join(processed_dir, "fraud.db")

# Where the Chroma DB will live
vector_db_dir=os.path.join("vector_store", "claims_index")

# Chroma collection name
collection_name="suspicious_claims"

# Local embedding model
embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"


def ensure_db_exists():
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite DB not found at: {db_path}")

def load_suspicious_claims() -> pd.DataFrame:
    
    conn=sqlite3.connect(db_path)
    df=pd.read_sql("SELECT * FROM suspicious_claims", conn)
    conn.close()

    # Ensure claim_date is datetime
    if "claim_date" in df.columns:
        df["claim_date"]=pd.to_datetime(df["claim_date"])
    return df


def build_claim_summary(row: pd.Series) -> str:

    claim_id=row.get("claim_id", "Unknown")
    date=row.get("claim_date", "")
    if pd.notna(date):
        date_str = pd.to_datetime(date).date().isoformat()
    else:
        date_str="Unknown date"
    specialty=row.get("specialty_clean") or row.get("specialty") or "Unknown specialty"
    provider_id=row.get("provider_id", "Unknown provider")
    city = row.get("city_clean") or row.get("location_city") or ""
    hospital = row.get("hospital_clean") or row.get("location_hospital") or ""
    amount=row.get("claim_amount", None)
    diagnosis_code=row.get("diagnosis_code", "")
    procedure_code=row.get("procedure_code", "")
    medication_code=row.get("medication_code", "")

    rules_triggered = row.get("fraud_rules_triggered", "")
    rule_reason = row.get("rule_based_fraud_reason", "") or row.get("fraud_reason", "")

    parts = []
    parts.append(f"Claim ID {claim_id} on {date_str} for specialty {specialty}.")
    parts.append(f"Provider {provider_id}")
    if hospital or city:
        loc_bits = []
        if hospital:
            loc_bits.append(hospital)
        if city:
            loc_bits.append(city)
        parts[-1] += f" at {' in '.join(loc_bits)}."

    if amount is not None and not pd.isna(amount):
        parts.append(f"Claim amount: {amount:.0f}.")

    if diagnosis_code or procedure_code or medication_code:
        codes_desc = []
        if diagnosis_code:
            codes_desc.append(f"diagnosis code {diagnosis_code}")
        if procedure_code:
            codes_desc.append(f"procedure code {procedure_code}")
        if medication_code:
            codes_desc.append(f"medication code {medication_code}")
        parts.append("Codes involved: "+", ".join(codes_desc) + ".")

    if rules_triggered:
        parts.append(f"Flagged suspicious by rules:{rules_triggered}.")
    if rule_reason:
        parts.append(f"Reason: {rule_reason}")

    summary=" ".join(parts)
    return summary


def get_embedding_model() -> SentenceTransformer:
    """Load the local sentence-transformers model."""
    print(f"Loading embedding model: {embedding_model_name} ...")
    model=SentenceTransformer(embedding_model_name)
    return model


def get_embeddings(model: SentenceTransformer, texts: List[str]) -> List[List[float]]:
    """Compute embeddings using the local model."""
    # convert_to_numpy=True gives a numpy array; we then convert to list
    emb=model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return emb.tolist()


def get_chroma_collection() -> chromadb.api.models.Collection.Collection:
    os.makedirs(vector_db_dir, exist_ok=True)

    client = chromadb.PersistentClient(
        path=vector_db_dir,
        settings=Settings(anonymized_telemetry=False),
    )

    collection=client.get_or_create_collection(
        name=collection_name,
        metadata={"description":"Suspicious claims for fraud detection RAG index"},
    )

    return collection


def prepare_documents(df: pd.DataFrame) -> Dict[str, List[Any]]:
    
    ids = []
    documents = []
    metadatas = []

    for _, row in df.iterrows():
        claim_id = str(row.get("claim_id"))
        if not claim_id or claim_id == "nan":
            # skip if claim_id is missing
            continue
        summary = build_claim_summary(row)
        ids.append(claim_id)
        documents.append(summary)
        meta = {
            "claim_id":claim_id,
            "provider_id":str(row.get("provider_id", "")),
            "specialty":str(row.get("specialty_clean") or row.get("specialty") or ""),
            "city":str(row.get("city_clean") or row.get("location_city") or ""),
            "hospital":str(row.get("hospital_clean") or row.get("location_hospital") or ""),
            "claim_date": str(row.get("claim_date", "")),
            "fraud_rules_triggered": str(row.get("fraud_rules_triggered", "")),
            "rule_engine_version": str(row.get("rule_engine_version", "")),
        }
        metadatas.append(meta)

    return {
        "ids": ids,
        "documents":documents,
        "metadatas":metadatas,
    }


def chunked(iterable,size:int):
    for i in range(0,len(iterable),size):
        yield iterable[i:i+size]


def main(batch_size: int = 128):
    print("=== RAG index builder (local embeddings) started ===")
    ensure_db_exists()
    print("Loading suspicious_claims from DB...")
    df=load_suspicious_claims()
    print(f"Suspicious claims loaded: {len(df)}")
    if df.empty:
        print("No suspicious claims found. Nothing to index.")
        return
    print("Preparing documents and metadata...")
    doc_dict=prepare_documents(df)
    ids=doc_dict["ids"]
    documents=doc_dict["documents"]
    metadatas=doc_dict["metadatas"]
    print(f"Prepared {len(ids)} documents for indexing.")

    # Initialize local embedding model and Chroma collection
    model=get_embedding_model()
    collection=get_chroma_collection()

    print("Indexing documents into Chroma (batched)...")

    for batch_indices in chunked(list(range(len(ids))), batch_size):
        batch_ids=[ids[i] for i in batch_indices]
        batch_docs=[documents[i] for i in batch_indices]
        batch_meta=[metadatas[i] for i in batch_indices]

        # Get embeddings for this batch
        embeddings = get_embeddings(model, batch_docs)

        # Upsert into Chroma
        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            embeddings=embeddings,
            metadatas=batch_meta,
        )

        print(f"Indexed batch of {len(batch_ids)} documents...")

    print("RAG index builder completed successfully")
    print(f"Total documents indexed: {len(ids)}")


if __name__ == "__main__":
    main()