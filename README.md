# Search Query Anomaly Detection

This project finds unusual search queries from clicks, impressions, click through rate and position with Isolation Forest. A Streamlit app lists and checks anomalies.

## Dataset

`Queries.csv` search console export, downloaded by the app from Hugging Face.

## Results

Unsupervised anomaly detection; no labeled evaluation metric applies.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Live demo: https://huggingface.co/spaces/selimyildirim18/Search-Query-Anomaly-Detection
