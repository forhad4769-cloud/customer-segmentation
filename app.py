"""
app.py  —  Brightline E-Commerce: Customer Segmentation Dashboard

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(APP_DIR, "src"))
import rfm as R  # noqa: E402

# ------------------------------------------------------------------ #
#  Page config                                                         #
# ------------------------------------------------------------------ #

st.set_page_config(
    page_title="Customer Segmentation | Brightline E-Commerce",
    page_icon="🛍️",
    layout="wide",
)

SEGMENT_COLORS = {
    "Champions":      "#1D9E75",
    "Loyal Customers":"#378ADD",
    "At Risk":        "#EF9F27",
    "New Customers":  "#7F77DD",
    "Lost":           "#D85A30",
}

# ------------------------------------------------------------------ #
#  Data                                                                #
# ------------------------------------------------------------------ #

@st.cache_data(show_spinner="Generating customer data and running segmentation…")
def get_data():
    return R.load_data()

df = get_data()

# ------------------------------------------------------------------ #
#  Sidebar filters                                                     #
# ------------------------------------------------------------------ #

st.sidebar.header("Filters")

all_segments = sorted(df["segment"].unique())
selected_segments = st.sidebar.multiselect("Segment", all_segments, default=all_segments)

all_locations = sorted(df["location"].unique())
selected_locations = st.sidebar.multiselect("Location", all_locations, default=all_locations)

all_channels = sorted(df["channel"].unique())
selected_channels = st.sidebar.multiselect("Channel", all_channels, default=all_channels)

spend_min, spend_max = int(df["monetary_bdt"].min()), int(df["monetary_bdt"].max())
spend_range = st.sidebar.slider(
    "Total spend (BDT)", spend_min, spend_max, (spend_min, spend_max), step=500
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data is 100% synthetic, generated with K-Means RFM segmentation "
    "for portfolio purposes. It does not represent any real business or customer."
)

filtered = df[
    df["segment"].isin(selected_segments)
    & df["location"].isin(selected_locations)
    & df["channel"].isin(selected_channels)
    & df["monetary_bdt"].between(*spend_range)
]

# ------------------------------------------------------------------ #
#  Header                                                              #
# ------------------------------------------------------------------ #

st.title("🛍️ Brightline E-Commerce — Customer Segmentation")
st.caption(
    "RFM analysis (Recency · Frequency · Monetary) + K-Means clustering on "
    "1,200 synthetic customers. Use the sidebar to filter and drill in."
)

if filtered.empty:
    st.warning("No customers match the current filters.")
    st.stop()

# ------------------------------------------------------------------ #
#  KPI row                                                             #
# ------------------------------------------------------------------ #

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Customers", f"{len(filtered):,}")
k2.metric("Avg spend (BDT)", f"{filtered['monetary_bdt'].mean():,.0f}")
k3.metric("Avg order value", f"{filtered['avg_order_value'].mean():,.0f}")
k4.metric("Avg frequency", f"{filtered['frequency'].mean():.1f}")
k5.metric("Avg recency (days)", f"{filtered['recency_days'].mean():.0f}")

st.markdown("---")

# ------------------------------------------------------------------ #
#  Row 1: Segment distribution + RFM scatter                          #
# ------------------------------------------------------------------ #

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Segment breakdown")
    seg_counts = filtered["segment"].value_counts().reset_index()
    seg_counts.columns = ["segment", "customers"]
    fig_pie = px.pie(
        seg_counts, names="segment", values="customers",
        color="segment", color_discrete_map=SEGMENT_COLORS,
        hole=0.45,
    )
    fig_pie.update_traces(textposition="outside", textinfo="percent+label")
    fig_pie.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10), height=360)
    st.plotly_chart(fig_pie, width='stretch')

with col2:
    st.subheader("Recency vs Monetary spend")
    fig_scatter = px.scatter(
        filtered,
        x="recency_days", y="monetary_bdt",
        color="segment", color_discrete_map=SEGMENT_COLORS,
        size="frequency", size_max=18,
        hover_data=["customer_id", "frequency", "avg_order_value", "channel"],
        labels={"recency_days": "Recency (days since last purchase)",
                "monetary_bdt": "Total spend (BDT)", "frequency": "Orders"},
        opacity=0.7,
    )
    fig_scatter.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360)
    st.plotly_chart(fig_scatter, width='stretch')

# ------------------------------------------------------------------ #
#  Row 2: Segment summary table + RFM radar                           #
# ------------------------------------------------------------------ #

col3, col4 = st.columns([3, 2])

with col3:
    st.subheader("Segment performance summary")
    summary = R.segment_summary(filtered).reset_index()
    summary.columns = ["Segment", "Customers", "Avg Recency (days)",
                       "Avg Frequency", "Avg Spend (BDT)", "Avg Order Value"]

    def colour_row(row):
        c = SEGMENT_COLORS.get(row["Segment"], "#ffffff")
        return [f"background-color: {c}18"] * len(row)

    styled = summary.style.apply(colour_row, axis=1).format({
        "Avg Recency (days)": "{:.0f}",
        "Avg Frequency": "{:.1f}",
        "Avg Spend (BDT)": "{:,.0f}",
        "Avg Order Value": "{:,.0f}",
    })
    st.dataframe(styled, width='stretch', hide_index=True)

with col4:
    st.subheader("RFM profile by segment")
    radar_data = (
        filtered.groupby("segment")[["r_score", "f_score", "m_score"]]
        .mean().reset_index()
    )
    categories = ["Recency Score", "Frequency Score", "Monetary Score"]
    fig_radar = go.Figure()
    for _, row in radar_data.iterrows():
        vals = [row["r_score"], row["f_score"], row["m_score"]]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals,
            theta=categories + [categories[0]],
            fill="toself",
            name=row["segment"],
            line_color=SEGMENT_COLORS.get(row["segment"], "#aaaaaa"),
            opacity=0.6,
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
        showlegend=True,
        margin=dict(l=10, r=10, t=10, b=10),
        height=340,
    )
    st.plotly_chart(fig_radar, width='stretch')

st.markdown("---")

# ------------------------------------------------------------------ #
#  Row 3: Channel mix + Category preferences                          #
# ------------------------------------------------------------------ #

col5, col6 = st.columns(2)

with col5:
    st.subheader("Channel mix by segment")
    ch = R.channel_breakdown(filtered)
    ch = ch[ch["segment"].isin(selected_segments)]
    fig_ch = px.bar(
        ch, x="customers", y="segment", color="channel",
        orientation="h",
        labels={"customers": "Customers", "segment": ""},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_ch.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340, legend_title="Channel")
    st.plotly_chart(fig_ch, width='stretch')

with col6:
    st.subheader("Top product categories by segment")
    cat = R.category_breakdown(filtered)
    # Keep top 3 categories per segment for readability
    cat = (
        cat.sort_values("customers", ascending=False)
        .groupby("segment").head(3)
        .reset_index(drop=True)
    )
    fig_cat = px.bar(
        cat, x="customers", y="preferred_category", color="segment",
        facet_col="segment", facet_col_wrap=3,
        color_discrete_map=SEGMENT_COLORS,
        labels={"customers": "Customers", "preferred_category": ""},
    )
    fig_cat.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
        height=340,
    )
    fig_cat.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(fig_cat, width='stretch')

st.markdown("---")

# ------------------------------------------------------------------ #
#  Row 4: Location heatmap + Age distribution                         #
# ------------------------------------------------------------------ #

col7, col8 = st.columns(2)

with col7:
    st.subheader("Customers by location and segment")
    loc = filtered.groupby(["location", "segment"]).size().reset_index(name="customers")
    fig_loc = px.bar(
        loc, x="location", y="customers", color="segment",
        color_discrete_map=SEGMENT_COLORS,
        labels={"customers": "Customers", "location": ""},
    )
    fig_loc.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340, legend_title="Segment")
    st.plotly_chart(fig_loc, width='stretch')

with col8:
    st.subheader("Age distribution by segment")
    fig_age = px.box(
        filtered, x="segment", y="age", color="segment",
        color_discrete_map=SEGMENT_COLORS,
        labels={"age": "Age", "segment": ""},
    )
    fig_age.update_layout(
        showlegend=False, margin=dict(l=10, r=10, t=10, b=10), height=340
    )
    st.plotly_chart(fig_age, width='stretch')

st.markdown("---")

# ------------------------------------------------------------------ #
#  Business recommendations                                            #
# ------------------------------------------------------------------ #

st.subheader("📋 What to do with each segment")

rec_data = {
    "Champions":       ("🏆", "Reward them. They buy often and spend most. Offer early access, loyalty perks, or referral incentives."),
    "Loyal Customers": ("💚", "Upsell and cross-sell. They trust the brand — recommend higher-value products or bundles."),
    "At Risk":         ("⚠️", "Re-engage now. Send personalised win-back offers before they become Lost. Time-sensitive discounts work well."),
    "New Customers":   ("🌱", "Nurture onboarding. Send welcome sequences, easy first-return policies, and category recommendations."),
    "Lost":            ("❌", "Last-chance campaign. A steep one-time discount or 'we miss you' email — if no response, deprioritise ad spend on this group."),
}

cols = st.columns(len(rec_data))
for col, (seg, (icon, text)) in zip(cols, rec_data.items()):
    c = SEGMENT_COLORS.get(seg, "#aaaaaa")
    col.markdown(
        f"<div style='border-left: 4px solid {c}; padding: 10px 12px; "
        f"background: {c}12; border-radius: 6px; height: 160px'>"
        f"<b>{icon} {seg}</b><br><small>{text}</small></div>",
        unsafe_allow_html=True,
    )

st.markdown("---")

# ------------------------------------------------------------------ #
#  Raw data download                                                   #
# ------------------------------------------------------------------ #

with st.expander("View filtered customer records"):
    display_cols = [
        "customer_id", "segment", "location", "channel", "preferred_category",
        "recency_days", "frequency", "monetary_bdt", "avg_order_value",
        "r_score", "f_score", "m_score", "rfm_score",
    ]
    st.dataframe(filtered[display_cols], width='stretch', hide_index=True)
    st.download_button(
        "Download filtered data as CSV",
        filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="brightline_customer_segments.csv",
        mime="text/csv",
    )

st.caption(
    "Built with pandas, scikit-learn, Plotly, and Streamlit. "
    "RFM segmentation via K-Means clustering on standardised Recency, Frequency, and Monetary features."
)
