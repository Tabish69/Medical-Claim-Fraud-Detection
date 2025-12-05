# Medical Claim Fraud Detection

In order to detect and examine suspicious insurance claims, this project offers an AI-driven Healthcare Fraud Detection System that combines ETL pipelines, rule-based analytics, machine learning anomaly detection, and a natural language interface driven by RAG.

 First, realistic fraud patterns like duplicate billing, unusual charge amounts, diagnosis-procedure mismatches, incorrect medication assignments, and abnormally high provider claim frequency are used to create synthetic healthcare claim data.  This data is cleaned, transformed, and loaded into a structured SQLite database using an ETL process.
 
Each claim is assessed using domain-inspired logic by a rule-based fraud engine, which then assigns comprehensible fraud labels.  In addition, an Isolation Forest model uses engineered features for unsupervised anomaly detection, allowing the system to identify hidden or unusual fraud behaviours that go beyond explicit rule definitions.  A single suspicious-claim dataset is created by combining the two outcomes.

 Each suspicious claim is transformed into a textual summary and embedded using MiniLM sentence embeddings to facilitate natural-language querying.  Semantic similarity search is made possible by the indexing of these embeddings in ChromaDB.  Using a combination of structured filtering and semantic RAG retrieval, a custom query engine parses user text to identify specialisations, date ranges, and fraud categories before retrieving the most pertinent suspicious claims.
 
Users can query the system in plain language (e.g., "Show cardio and onco frauds in July 2024"), view thorough explanations, examine system insights, and analyse fraud trends through visual dashboards using an interactive interface provided by a Chatbot UI based on Streamlit.

 All things considered, the project offers a comprehensive end-to-end fraud detection ecosystem that combines rules, machine learning, natural language processing, and semantic search, providing accuracy and interpretability while showcasing cutting-edge AI techniques.