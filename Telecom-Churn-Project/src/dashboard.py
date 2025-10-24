
import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")
st.title("📈 Telecom Market Churn Risk Dashboard")

@st.cache_resource
def load_model_and_data():
    model_path = os.path.join('..', 'models', 'churn_prediction_pipeline.pkl')
    pipeline = joblib.load(model_path)
    data_path = os.path.join('..', 'data', 'final', 'telecom_data_with_features.csv')
    df = pd.read_csv(data_path, parse_dates=['date'])
    return pipeline, df

pipeline, df = load_model_and_data()

@st.cache_data
def get_predictions(_df, _pipeline):
    features_to_drop = [
        'target_churn', 'year', 'month', 'circle', 'service_provider', 'unit', 'notes',
        'date', 'value', 'subscriber_change_pct', 'churn_binary'
    ]
    X = _df.drop(columns=features_to_drop, errors='ignore')
    _df['churn_probability'] = _pipeline.predict_proba(X)[:, 1]
    return _df

df_with_preds = get_predictions(df, pipeline)

st.sidebar.header("Dashboard Filters")
selected_year = st.sidebar.slider(
    "Select Year", 
    min_value=df_with_preds['date'].dt.year.min(), 
    max_value=df_with_preds['date'].dt.year.max(),
    value=df_with_preds['date'].dt.year.max()
)
filtered_df_year = df_with_preds[df_with_preds['date'].dt.year == selected_year]
selected_circles = st.sidebar.multiselect(
    "Select Circles",
    options=sorted(filtered_df_year['circle'].unique()),
    default=filtered_df_year['circle'].unique()[:5]
)

if selected_circles:
    filtered_df = filtered_df_year[(filtered_df_year['circle'].isin(selected_circles))]

    st.header(f"Churn Risk Analysis for {selected_year}")
    avg_risk = filtered_df['churn_probability'].mean()
    high_risk_count = (filtered_df['churn_probability'] > 0.7).sum()
    col1, col2, col3 = st.columns(3)
    col1.metric("Selected Circles", len(selected_circles))
    col2.metric("Average Churn Risk", f"{avg_risk:.2%}")
    col3.metric("High-Risk Cases (>70%)", f"{high_risk_count:,}")

    st.markdown("---")
    st.subheader("Churn Risk Heatmap: Operator vs. Month")

    try:
        heatmap_data = filtered_df.pivot_table(
            values='churn_probability',
            index='service_provider',
            columns=filtered_df['date'].dt.month,
            aggfunc='mean'
        ).rename(columns={i: pd.to_datetime(f'2024-{i}-01').strftime('%b') for i in range(1, 13)})

        fig_heatmap = px.imshow(
            heatmap_data,
            labels=dict(x="Month", y="Service Provider", color="Avg. Churn Risk"),
            color_continuous_scale="Reds",
            title=f"Average Monthly Churn Risk in {', '.join(selected_circles)}"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    except Exception as e:
        st.error("Could not generate heatmap. Please select different filters.")

    st.subheader("Top High-Risk Records in Selection")
    top_risk_df = filtered_df.sort_values('churn_probability', ascending=False)
    display_cols = ['date', 'circle', 'service_provider', 'market_share', 'churn_probability']
    st.dataframe(top_risk_df[display_cols].head(10).style.format({'market_share': '{:.2%}', 'churn_probability': '{:.2%}'}))
else:
    st.warning("Please select at least one circle.")

