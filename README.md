# Brightline E-Commerce — Customer Segmentation

An interactive customer segmentation dashboard using **RFM analysis** and
**K-Means clustering**, built on a synthetic retail dataset.

**Live demo:** *(add your Streamlit Community Cloud URL here after deploying)*
**Related project:** [Brightline HR Analytics](https://github.com/forhad4769-cloud/hr-analytics-dashboard)

---

## What it does

Segments 1,200 synthetic e-commerce customers into 5 actionable groups
using the RFM framework:

| Dimension | Question |
|---|---|
| **Recency** | How recently did the customer buy? |
| **Frequency** | How often do they buy? |
| **Monetary** | How much do they spend in total? |

Each customer gets a 1–5 score on each dimension, then K-Means clustering
groups them into: **Champions · Loyal Customers · At Risk · New Customers · Lost**

The dashboard turns that into a filterable, interactive tool with business
recommendations for each segment.

## Why this project

Customer segmentation is one of the most widely used analytical techniques
in retail, e-commerce, and CRM. This project demonstrates end-to-end skills:
data generation, feature engineering (RFM scoring), unsupervised ML (K-Means),
and dashboard design — applied to a realistic Bangladeshi retail context.

## The data is synthetic

All 1,200 customer records are generated programmatically in memory
(`src/rfm.py`) using seeded randomisation. No real customer data was used
and none is stored on disk — the app generates everything fresh on load.

## Dashboard panels

- **KPI cards** — headcount, average spend, order value, frequency, recency
- **Segment breakdown** — donut chart of customer distribution
- **Recency vs Monetary scatter** — spot clusters visually; bubble size = frequency
- **Segment performance table** — per-segment averages across all RFM dimensions
- **RFM radar chart** — see each segment's strengths and weaknesses at a glance
- **Channel mix** — where each segment shops (app, web, in-store, social)
- **Category preferences** — top product categories per segment
- **Location breakdown** — segment distribution across Bangladeshi cities
- **Age distribution** — box plots per segment
- **Business recommendations** — one-line action for each segment
- **Raw data + CSV download** — full filtered record export

## Running locally

```bash
git clone https://github.com/<your-username>/customer-segmentation.git
cd customer-segmentation
pip install -r requirements.txt
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push to GitHub (public repo)
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Select the repo, branch `main`, main file `app.py`
4. Deploy — no extra config needed

## Tech stack

Python · pandas · NumPy · scikit-learn (K-Means) · Plotly · Streamlit

## File structure

```
customer-segmentation/
├── app.py              # Streamlit dashboard
├── src/
│   └── rfm.py          # Data generation, RFM scoring, K-Means clustering
├── requirements.txt
└── README.md
```

## About

Built by Forhad Bin Aziz, HR Operations & Analytics professional.
[LinkedIn](https://linkedin.com/in/forhad-bin-aziz)
