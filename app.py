import streamlit as st
import pandas as pd
import numpy as np
import joblib
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Search Query Anomaly Detection")
st.title("Search Query Anomaly Detection")
st.write("Detect anomalous search queries based on Clicks, Impressions, CTR, and Position.")

REPO = "selimyildirim18/Anomaly-Detection"

@st.cache_resource
def load_data():
    try:
        model_path = hf_hub_download(repo_id=REPO, filename="iso_forest.pkl", repo_type="dataset")
        csv_path = hf_hub_download(repo_id=REPO, filename="Queries.csv", repo_type="dataset")

        iso = joblib.load(model_path)

        df = pd.read_csv(csv_path)
        df["CTR"] = (
            df["CTR"].astype(str)
            .str.replace("%", "", regex=False)
            .astype(float) / 100
        )
        df["Top queries"] = df["Top queries"].astype(str).str.strip()

        features = df[["Clicks", "Impressions", "CTR", "Position"]].copy()
        df["anomaly"] = iso.predict(features)
        df["anomaly_score"] = iso.decision_function(features)
        df["Status"] = df["anomaly"].map({1: "Normal", -1: "Anomaly"})

        return iso, df
    except Exception as e:
        st.error(f"Yuklenemedi: {e}")
        return None, None

with st.spinner("Loading model and data..."):
    iso, df = load_data()

if iso is not None and df is not None:
    tab1, tab2, tab3 = st.tabs(["Overview", "Anomalies", "Manual Check"])

    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Queries", f"{len(df):,}")
        col2.metric("Anomalies", f"{(df['anomaly'] == -1).sum()}")
        col3.metric("Avg CTR", f"{df['CTR'].mean():.2%}")
        col4.metric("Avg Position", f"{df['Position'].mean():.1f}")

        st.divider()

        st.subheader("Top Queries by Clicks")
        top_clk = df.nlargest(10, "Clicks")[["Top queries", "Clicks", "Impressions", "CTR", "Position", "Status"]]
        st.dataframe(top_clk, use_container_width=True)

        st.subheader("Top Queries by CTR")
        top_ctr = df.nlargest(10, "CTR")[["Top queries", "Clicks", "Impressions", "CTR", "Position", "Status"]]
        st.dataframe(top_ctr, use_container_width=True)

        st.subheader("Bottom Queries by CTR")
        bot_ctr = df.nsmallest(10, "CTR")[["Top queries", "Clicks", "Impressions", "CTR", "Position", "Status"]]
        st.dataframe(bot_ctr, use_container_width=True)

    with tab2:
        anom = df[df["anomaly"] == -1].sort_values("anomaly_score")[
            ["Top queries", "Clicks", "Impressions", "CTR", "Position", "anomaly_score"]
        ]
        anom["CTR"] = anom["CTR"].apply(lambda x: f"{x:.2%}")
        anom["anomaly_score"] = anom["anomaly_score"].round(4)

        st.subheader(f"{len(anom)} Anomalies Detected")
        st.dataframe(anom, use_container_width=True)

        csv_out = anom.to_csv(index=False).encode("utf-8")
        st.download_button("Download Anomalies", csv_out, "anomalies.csv", "text/csv")

    with tab3:
        st.write("Enter query metrics to check if it's an anomaly.")

        col1, col2 = st.columns(2)
        with col1:
            clicks = st.number_input("Clicks", min_value=0, value=100)
            imp = st.number_input("Impressions", min_value=0, value=1000)
        with col2:
            ctr = st.number_input("CTR (%)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)
            pos = st.number_input("Position", min_value=1.0, max_value=100.0, value=10.0, step=0.1)

        if st.button("Check"):
            in_df = pd.DataFrame([[clicks, imp, ctr / 100, pos]],
                                  columns=["Clicks", "Impressions", "CTR", "Position"])
            pred = iso.predict(in_df)[0]
            score = iso.decision_function(in_df)[0]

            if pred == -1:
                st.error(f"**Anomaly Detected!** Score: {score:.4f}")
            else:
                st.success(f"**Normal Query.** Score: {score:.4f}")
