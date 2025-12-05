#!/usr/bin/env python
"""
Streamlit chatbot UI for fraud detection RAG system.

Features:
- Text input for user queries.
- Calls query_engine.query_suspicious_claims(user_query, top_k=10).
- Displays:
    - High-level metrics
    - Table of suspicious claims
    - Multiple analytics visualizations
    - Narrative explanation (rule-based summary; no external LLM cost)
"""

import os
from typing import List
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from query_engine import query_suspicious_claims, QueryResponse




def generate_narrative_explanation(resp: QueryResponse) -> str:

    if not resp.results:
        return (
            "I couldn't find any suspicious claims matching your query. "
            "You might try broadening the date range or removing some filters."
        )

    df_rows = [item.claim_row for item in resp.results]
    df = pd.DataFrame(df_rows)

    # Basic stats
    total_candidates = resp.filtered_count or resp.total_suspicious
    top_k = resp.top_k

    specialties = df["specialty_clean"].fillna(df.get("specialty")).value_counts()
    top_specialties = ", ".join(
        [f"{spec} ({cnt})" for spec, cnt in specialties.head(3).items()]
    )

    # Fraud rule distribution
    if "fraud_rules_triggered" in df.columns:
        rule_counts = (
            df["fraud_rules_triggered"]
            .fillna("")
            .str.split(";")
            .explode()
            .str.strip()
        )
        rule_counts = rule_counts[rule_counts != ""].value_counts()
    else:
        rule_counts = pd.Series(dtype=int)

    if not rule_counts.empty:
        top_rules_str = ", ".join(
            [f"{rule} ({cnt})" for rule, cnt in rule_counts.head(3).items()]
        )
    else:
        top_rules_str = "N/A"

    # Amount stats
    if "claim_amount" in df.columns:
        total_amount = float(df["claim_amount"].sum())
        avg_amount = float(df["claim_amount"].mean())
    else:
        total_amount = 0.0
        avg_amount = 0.0

    # Build a narrative
    lines: List[str] = []

    lines.append(
        f"I analyzed your query and retrieved {top_k} of the most relevant suspicious claims "
        f"out of {total_candidates} candidate suspicious claims."
    )

    lines.append(
        f"Across these results, the total claimed amount is approximately ₹{total_amount:,.0f}, "
        f"with an average claim size of around ₹{avg_amount:,.0f}."
    )

    if top_specialties:
        lines.append(
            f"The most frequently appearing specialties in the retrieved set are: {top_specialties}."
        )

    if top_rules_str != "N/A":
        lines.append(
            f"In terms of fraud patterns, the dominant rule triggers are: {top_rules_str}."
        )

    # Call out a few notable claims
    lines.append("")
    lines.append("Here are some notable suspicious claims:")

    for item in resp.results[:3]:
        row = item.claim_row
        date_str = str(row.get("claim_date", ""))[:10]
        specialty = row.get("specialty_clean") or row.get("specialty", "Unknown")
        amount = row.get("claim_amount", "Unknown")
        rules = row.get("fraud_rules_triggered", "")
        reason = row.get("rule_based_fraud_reason", "") or row.get("fraud_reason", "")

        lines.append(
            f"- Claim {item.claim_id} on {date_str} in {specialty} for about ₹{amount:,.0f} "
            f"was flagged due to: {rules}. {reason}"
        )

    lines.append("")
    lines.append(
        "An investigator should review these claims in detail, focusing on high amounts, "
        "repeated billing for the same patient and procedure, and inconsistencies between "
        "diagnosis, procedures, and medications."
    )

    return " ".join(lines)




def plot_by_specialty(df: pd.DataFrame):
    if df.empty:
        st.info("No data to plot by specialty.")
    else:
        spec_series = df["specialty_clean"].fillna(df.get("specialty"))
        grouped = df.groupby(spec_series)["claim_amount"].sum().sort_values(ascending=False)

        if grouped.empty:
            st.info("No claim amount data available for plotting by specialty.")
        else:
            fig, ax = plt.subplots()
            grouped.plot(kind="bar", ax=ax)
            ax.set_ylabel("Total Suspicious Claim Amount")
            ax.set_xlabel("Specialty")
            ax.set_title("Suspicious Claim Amount by Specialty")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)


def plot_by_fraud_rule(df: pd.DataFrame):
    if df.empty or "fraud_rules_triggered" not in df.columns:
        st.info("No data to plot by fraud rule.")
    else:
        rules = (
            df["fraud_rules_triggered"]
            .fillna("")
            .str.split(";")
            .explode()
            .str.strip()
        )
        rules = rules[rules != ""]
        if rules.empty:
            st.info("No fraud rule information available for plotting.")
        else:
            counts = rules.value_counts()

            fig, ax = plt.subplots()
            counts.plot(kind="bar", ax=ax)
            ax.set_ylabel("Number of Suspicious Claims")
            ax.set_xlabel("Fraud Rule")
            ax.set_title("Distribution of Fraud Patterns")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)


def plot_time_series(df: pd.DataFrame):
    if df.empty or "claim_date" not in df.columns:
        st.info("No data to plot over time.")
        return

    # Ensure datetime
    dates = pd.to_datetime(df["claim_date"], errors="coerce")
    df_ts = df.copy()
    df_ts["claim_month"] = dates.dt.to_period("M").astype(str)
    grp = df_ts.groupby("claim_month")["claim_id"].count().sort_index()

    if grp.empty:
        st.info("No valid dates for time-series plot.")
        return

    fig, ax = plt.subplots()
    grp.plot(kind="line", marker="o", ax=ax)
    ax.set_ylabel("Number of Suspicious Claims")
    ax.set_xlabel("Month")
    ax.set_title("Suspicious Claims Over Time (by Month)")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)


def plot_top_providers(df: pd.DataFrame, top_n: int = 10):
    if df.empty or "provider_id" not in df.columns:
        st.info("No provider data available for plotting.")
        return

    grp = (
        df.groupby("provider_id")["claim_amount"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
    )

    if grp.empty:
        st.info("No claim amount data for providers.")
        return

    fig, ax = plt.subplots()
    grp.plot(kind="barh", ax=ax)
    ax.set_xlabel("Total Suspicious Claim Amount")
    ax.set_ylabel("Provider ID")
    ax.set_title(f"Top {top_n} Providers by Suspicious Claim Amount")
    plt.gca().invert_yaxis()
    st.pyplot(fig)


def plot_amount_distribution(df: pd.DataFrame):
    if df.empty or "claim_amount" not in df.columns:
        st.info("No claim amount data for distribution plot.")
        return

    amounts = df["claim_amount"].dropna()
    if amounts.empty:
        st.info("No valid claim amounts to plot.")
        return

    fig, ax = plt.subplots()
    ax.hist(amounts, bins=20)
    ax.set_xlabel("Claim Amount")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Suspicious Claim Amounts")
    st.pyplot(fig)


def show_suspicion_source_stats(df: pd.DataFrame):

    if df.empty or "suspicion_source" not in df.columns:
        st.info("No suspicion_source information (run ML anomaly detection to enable this).")
        return

    counts = df["suspicion_source"].value_counts()

    st.write("Suspicion source breakdown (for retrieved results):")
    st.write(counts)

    fig, ax = plt.subplots()
    counts.plot(kind="bar", ax=ax)
    ax.set_ylabel("Count of Suspicious Claims")
    ax.set_xlabel("Source")
    ax.set_title("How Were These Claims Flagged?")
    plt.xticks(rotation=0)
    st.pyplot(fig)




def main():
    st.set_page_config(
        page_title="Fraud Detection Chatbot (ETL + RAG)",
        layout="wide",
    )

    st.title("💬 Fraud Detection Assistant (ETL + Rules + ML + RAG)")
    st.markdown(
        "Ask questions about **suspicious healthcare claims**. "
        "For example: `Show me suspicious claims in Cardiology last month`, "
        "`Find duplicate billing in Oncology this year`, or "
        "`Show disease vs treatment mismatch cases with wrong medication`."
    )

    # Sidebar info
    with st.sidebar:
        st.header("About")
        st.write(
            "This app uses:\n"
            "- Synthetic claims data generated via ETL\n"
            "- Rule-based fraud detection to flag suspicious claims\n"
            "- Optional ML-based anomaly detection (IsolationForest)\n"
            "- Local MiniLM embeddings + Chroma for semantic search (RAG)\n"
            "- A rule-based narrative summarizer (no external LLM cost)"
        )
        st.markdown("---")
        st.write("Project phases implemented:")
        st.write("1️⃣ Data & ETL\n2️⃣ Rules engine\n3️⃣ ML anomaly detection\n4️⃣ RAG index\n5️⃣ Query engine\n6️⃣ Chatbot UI")

    # Session state for chat history (simple)
    if "history" not in st.session_state:
        st.session_state.history = []

    # Input area
    st.subheader("Ask a question")
    user_query = st.text_input(
        "Enter your query:",
        value="Show me suspicious claims in Cardiology last month",
        help="You can mention specialties, time ranges, or fraud types like duplicate billing, mismatch, wrong medication, etc.",
    )

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        run_query = st.button("🔍 Analyze")

    if run_query and user_query.strip():
        with st.spinner("Analyzing suspicious claims..."):
            try:
                resp = query_suspicious_claims(user_query=user_query, top_k=10)
            except Exception as e:
                st.error(f"Error while querying: {e}")
                return

        # Save to history (store the response object directly)
        st.session_state.history.insert(0, resp)

    # Display last response (most recent)
    if st.session_state.history:
        resp: QueryResponse = st.session_state.history[0]

        st.subheader("Results")

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(
                "Total suspicious claims in DB",
                value=resp.total_suspicious,
            )
        with m2:
            st.metric(
                "Matched candidate claims (filters)",
                value=resp.filtered_count or resp.total_suspicious,
            )
        with m3:
            st.metric(
                "Total claim amount (filtered)",
                value=f"₹{resp.total_amount_filtered:,.0f}",
            )
        # If suspicion_source is present, show how many are from ML vs rules in this top-k
        rows_current = [item.claim_row for item in resp.results]
        df_current = pd.DataFrame(rows_current)
        ml_count_display = ""
        if not df_current.empty and "suspicion_source" in df_current.columns:
            ml_only = (df_current["suspicion_source"] == "ml_only").sum()
            rule_only = (df_current["suspicion_source"] == "rule_only").sum()
            both = (df_current["suspicion_source"] == "both").sum()
            ml_count_display = f"ML-only: {ml_only}, Rules-only: {rule_only}, Both: {both}"
        with m4:
            st.metric(
                "Flagging breakdown (top-k)",
                value=ml_count_display if ml_count_display else "rules/ML mix",
            )

        # Narrative explanation ("LLM-style")
        st.markdown("### 🧠 Narrative Explanation")
        explanation = generate_narrative_explanation(resp)
        st.write(explanation)

        # Table of results
        st.markdown("### 📋 Top Suspicious Claims")
        rows = [item.claim_row for item in resp.results]
        df_res = pd.DataFrame(rows)
        if not df_res.empty:
            # Show a cleaner subset of columns if available
            candidate_cols = [
                "claim_id",
                "claim_date",
                "specialty_clean",
                "provider_id",
                "claim_amount",
                "fraud_rules_triggered",
                "suspicion_source",
            ]
            display_cols = [c for c in candidate_cols if c in df_res.columns]
            if display_cols:
                st.dataframe(df_res[display_cols])
            else:
                st.dataframe(df_res)
        else:
            st.info("No suspicious claims found for this query.")

        # Advanced analytics
        st.markdown("### 📊 Advanced Analytics")
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "By Specialty",
                "By Fraud Rule",
                "Time Series",
                "Top Providers",
                "Amount Distribution & Sources",
            ]
        )

        with tab1:
            st.markdown("#### Suspicious Amount by Specialty")
            plot_by_specialty(df_res)

        with tab2:
            st.markdown("#### Suspicious Claims by Fraud Pattern")
            plot_by_fraud_rule(df_res)

        with tab3:
            st.markdown("#### Suspicious Claims Over Time")
            plot_time_series(df_res)

        with tab4:
            st.markdown("#### Top Providers by Suspicious Amount")
            plot_top_providers(df_res, top_n=10)

        with tab5:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### Distribution of Suspicious Claim Amounts")
                plot_amount_distribution(df_res)
            with col_b:
                st.markdown("#### How Were These Claims Flagged?")
                show_suspicion_source_stats(df_res)

        # History section
        with st.expander("Previous queries (this session)"):
            for h in st.session_state.history[1:5]:
                st.write(f"- {h.query}")

    else:
        st.info("Enter a query above and click **Analyze** to see suspicious claim insights.")


if __name__ == "__main__":
    main()
