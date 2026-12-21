
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CustomerIQ | Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "customer_segments.csv"
MODEL_PATH = BASE_DIR / "customeriq_model.pkl"

# ==========================================
# 2. PROFESSIONAL COLOR THEME
# ==========================================

BG = "#A9BAC7"
CHART_BG = "#DCE5EB"
CARD = "#192941"
SIDEBAR_BG = "#101C30"

TEAL = "#55C6B3"
PURPLE = "#A78BFA"
BLUE = "#65A9F5"
AMBER = "#F5B85C"
PINK = "#F472B6"

SEGMENT_COLORS = {
    "Average Customers": TEAL,
    "Premium Customers": PURPLE,
    "High Potential Customers": BLUE,
    "Careful Spenders": AMBER,
    "Budget Customers": PINK
}

SEGMENT_NAMES = {
    1: "Average Customers",
    2: "Premium Customers",
    3: "High Potential Customers",
    4: "Careful Spenders",
    5: "Budget Customers"
}

RECOMMENDATIONS = {
    "Average Customers":
        "Introduce loyalty programs, regular customer offers and reward points.",

    "Premium Customers":
        "Provide premium rewards, exclusive membership benefits and personalized experiences.",

    "High Potential Customers":
        "Offer affordable deals, product recommendations and attractive combo offers.",

    "Careful Spenders":
        "Use targeted promotions, seasonal discounts and product bundles to encourage purchases.",

    "Budget Customers":
        "Focus on value-for-money products, discounts and affordable shopping packages."
}

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* MAIN DASHBOARD BACKGROUND */

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #A9BAC7 !important;
}

[data-testid="stHeader"] {
    background-color: #A9BAC7 !important;
}

/* MAIN CONTENT TEXT */

[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] .stMarkdown {
    color: #101C30;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #101C30 !important;
    border-right: 1px solid #30445F;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    color: #55C6B3 !important;
}

/* PAGE HEADINGS */

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #101C30;
    letter-spacing: -1px;
}

.subtitle {
    color: #40566D;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #101C30;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 12px;
}

/* METRIC CARDS */

.metric-card {
    background: linear-gradient(135deg, #192941, #203651);
    border: 1px solid #30445F;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #A9B9CC;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

/* INSIGHT CARDS */

.insight-card {
    background-color: #192941;
    border: 1px solid #30445F;
    border-left: 4px solid #55C6B3;
    border-radius: 10px;
    padding: 17px;
    margin-bottom: 12px;
}

.insight-card p {
    color: #E2E8F0 !important;
}

.insight-card h3 {
    margin-top: 0;
}

/* PREDICTION HELP BOX */

.prediction-help {
    background-color: #192941;
    border-left: 4px solid #55C6B3;
    border-radius: 10px;
    padding: 17px;
    margin-bottom: 15px;
    color: #FFFFFF !important;
    font-size: 15px;
}

.prediction-help p {
    color: #FFFFFF !important;
    margin: 0;
}

/* DATAFRAME */

div[data-testid="stDataFrame"] {
    border: 1px solid #8FA5B5;
    border-radius: 10px;
}

/* NORMAL BUTTONS */

.stButton button {
    background: linear-gradient(90deg, #55C6B3, #65A9F5);
    color: #101C30 !important;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}

.stButton button:hover {
    color: white !important;
    border: 1px solid #55C6B3;
}

/* DOWNLOAD BUTTON */

[data-testid="stDownloadButton"] button {
    background-color: #FFFFFF !important;
    color: #101C30 !important;
    border: 1px solid #DCE5EB !important;
    border-radius: 9px;
    font-weight: 700;
}

[data-testid="stDownloadButton"] button p,
[data-testid="stDownloadButton"] button span,
[data-testid="stDownloadButton"] button div {
    color: #101C30 !important;
}

[data-testid="stDownloadButton"] button:hover {
    background-color: #EAF0F4 !important;
    border: 1px solid #65A9F5 !important;
}

/* MAIN HEADINGS */

h1, h2, h3 {
    color: #101C30;
}

/* INPUTS */

[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background-color: #FFFFFF !important;
    color: #101C30 !important;
    border: 1px solid #DCE5EB !important;
}

/* INPUT LABELS */

[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,
[data-testid="stSlider"] label {
    color: #101C30 !important;
}

/* SELECT BOX */

[data-testid="stMain"] [data-baseweb="select"] {
    background-color: #F4F7F9;
}

/* SIDEBAR TEXT */

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if "Segment" not in df.columns and "Cluster" in df.columns:
        df["Segment"] = df["Cluster"].map(SEGMENT_NAMES)

    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
    model_data = load_model()

    model = model_data["model"]
    scaler = model_data["scaler"]
    features = model_data["features"]

except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.info("Please run analysis.py first and check that both output files exist.")
    st.stop()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================
# 5. DATA PREPARATION
# ==========================================

required_columns = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
    "Cluster",
    "Segment"
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error(f"Missing columns in customer_segments.csv: {missing_columns}")
    st.stop()

df["Segment"] = df["Segment"].fillna(
    df["Cluster"].map(SEGMENT_NAMES)
)

df["Cluster"] = df["Cluster"].astype(int)

total_customers = len(df)
total_segments = df["Cluster"].nunique()
average_age = df["Age"].mean()
average_income = df["Annual Income (k$)"].mean()
average_spending = df["Spending Score (1-100)"].mean()

profile = (
    df.groupby(["Cluster", "Segment"])
    .agg(
        Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    )
    .reset_index()
)


# ==========================================
# 6. REUSABLE CHART SETTINGS
# ==========================================

def apply_chart_theme(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=CHART_BG,
        font=dict(color="#101C30", family="Arial"),
        title_font=dict(color="#101C30", size=18),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#101C30")
        ),
        xaxis=dict(
            gridcolor="#B7C6D1",
            zerolinecolor="#9EAFBC",
            tickfont=dict(color="#101C30"),
            title_font=dict(color="#101C30")
        ),
        yaxis=dict(
            gridcolor="#B7C6D1",
            zerolinecolor="#9EAFBC",
            tickfont=dict(color="#101C30"),
            title_font=dict(color="#101C30")
        )
    )
    return fig


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_heading(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# CustomerIQ")
st.sidebar.markdown("### CUSTOMER INTELLIGENCE")
st.sidebar.caption("Data Science | K-Means Clustering")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Customer Analytics",
        "Segmentation",
        "Customer Explorer",
        "Segment Prediction",
        "Business Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### DATASET INFORMATION")
st.sidebar.write(f"Total Records: **{total_customers}**")
st.sidebar.write("Features: **5 original columns**")
st.sidebar.write(f"Clusters: **{total_segments}**")
st.sidebar.caption("Model: K-Means Clustering")

st.sidebar.divider()
st.sidebar.caption("CustomerIQ | Customer Segmentation System")


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    page_heading(
        "Customer Intelligence Overview",
        "Understand your customers. Discover meaningful segments. Make smarter business decisions."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL CUSTOMERS", f"{total_customers:,}")

    with c2:
        metric_card("CUSTOMER SEGMENTS", f"{total_segments}")

    with c3:
        metric_card("AVERAGE INCOME", f"${average_income:.1f}k")

    with c4:
        metric_card("AVG. SPENDING SCORE", f"{average_spending:.1f}/100")

    st.markdown(
        '<div class="section-title">Customer Distribution</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        segment_counts = df["Segment"].value_counts().reset_index()
        segment_counts.columns = ["Segment", "Customers"]

        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.58,
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Customer Segment Distribution"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    with col2:
        fig = px.bar(
            profile,
            x="Segment",
            y="Customers",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Customers Across Segments",
            text="Customers"
        )

        fig.update_traces(textposition="outside")

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    st.markdown(
        '<div class="section-title">Segment Summary</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        profile.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        '<div class="small-note">Insights are based on the uploaded Mall Customers dataset and the generated K-Means cluster labels.</div>',
        unsafe_allow_html=True
    )


# ==========================================
# PAGE 2: CUSTOMER ANALYTICS
# ==========================================

elif page == "Customer Analytics":

    page_heading(
        "Customer Analytics",
        "Explore customer demographics, income patterns and spending behaviour."
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df,
            x="Age",
            nbins=20,
            color_discrete_sequence=[TEAL],
            title="Customer Age Distribution"
        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    with col2:
        fig = px.histogram(
            df,
            x="Annual Income (k$)",
            nbins=20,
            color_discrete_sequence=[PURPLE],
            title="Annual Income Distribution"
        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    col3, col4 = st.columns(2)

    with col3:
        fig = px.histogram(
            df,
            x="Spending Score (1-100)",
            nbins=20,
            color_discrete_sequence=[AMBER],
            title="Customer Spending Score Distribution"
        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    with col4:
        fig = px.scatter(
            df,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Gender",
            hover_data=["CustomerID", "Age"],
            title="Annual Income vs Spending Score",
            color_discrete_sequence=[TEAL, PINK]
        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    st.markdown(
        '<div class="section-title">Demographic Summary</div>',
        unsafe_allow_html=True
    )

    gender_counts = df["Gender"].value_counts().reset_index()
    gender_counts.columns = ["Gender", "Customers"]

    st.dataframe(
        gender_counts,
        use_container_width=True,
        hide_index=True
    )

    st.write(f"**Average customer age:** {average_age:.1f} years")
    st.write(f"**Average annual income:** ${average_income:.1f}k")
    st.write(f"**Average spending score:** {average_spending:.1f}")


# ==========================================
# PAGE 3: SEGMENTATION
# ==========================================

elif page == "Segmentation":

    page_heading(
        "Customer Segmentation",
        "Explore the five customer groups identified using the K-Means clustering algorithm."
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            profile,
            x="Segment",
            y="Customers",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Cluster Size Comparison",
            text="Customers"
        )

        fig.update_traces(textposition="outside")

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    with col2:
        fig = px.scatter(
            df,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_data=["CustomerID", "Age", "Gender"],
            title="K-Means Customer Segments"
        )

        fig.update_traces(
            marker=dict(size=10, opacity=0.8)
        )

        st.plotly_chart(
            apply_chart_theme(fig),
            use_container_width=True
        )

    fig = go.Figure()

    for segment in profile["Segment"]:

        row = profile[profile["Segment"] == segment].iloc[0]

        fig.add_trace(
            go.Bar(
                name=segment,
                x=["Average Income", "Average Spending"],
                y=[
                    row["Average_Income"],
                    row["Average_Spending"]
                ],
                marker_color=SEGMENT_COLORS.get(segment, BLUE)
            )
        )

    fig.update_layout(
        barmode="group",
        title="Average Income and Spending by Segment",
        yaxis_title="Average Value"
    )

    st.plotly_chart(
        apply_chart_theme(fig),
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">Cluster Profile</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        profile.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Note: Income is measured in thousands of dollars (k$). "
        "Spending Score ranges from 1 to 100."
    )


# ==========================================
# PAGE 4: CUSTOMER EXPLORER
# ==========================================

elif page == "Customer Explorer":

    page_heading(
        "Customer Explorer",
        "Search, filter and inspect individual customer records."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_gender = st.multiselect(
            "Select Gender",
            options=sorted(df["Gender"].dropna().unique()),
            default=sorted(df["Gender"].dropna().unique())
        )

    with col2:
        selected_segments = st.multiselect(
            "Select Customer Segments",
            options=sorted(df["Segment"].dropna().unique()),
            default=sorted(df["Segment"].dropna().unique())
        )

    with col3:
        search_id = st.text_input(
            "Search Customer ID",
            placeholder="Enter Customer ID"
        )

    age_range = st.slider(
        "Filter by Age",
        int(df["Age"].min()),
        int(df["Age"].max()),
        (
            int(df["Age"].min()),
            int(df["Age"].max())
        )
    )

    income_range = st.slider(
        "Annual Income Range (k$)",
        float(df["Annual Income (k$)"].min()),
        float(df["Annual Income (k$)"].max()),
        (
            float(df["Annual Income (k$)"].min()),
            float(df["Annual Income (k$)"].max())
        )
    )

    filtered_df = df[
        (df["Gender"].isin(selected_gender)) &
        (df["Segment"].isin(selected_segments)) &
        (df["Age"].between(age_range[0], age_range[1])) &
        (df["Annual Income (k$)"].between(
            income_range[0],
            income_range[1]
        ))
    ]

    if search_id.strip():
        filtered_df = filtered_df[
            filtered_df["CustomerID"].astype(str).str.contains(
                search_id.strip(),
                case=False,
                na=False
            )
        ]

    st.markdown(
        f"### Showing **{len(filtered_df)}** matching customers"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Filtered Customer Data",
        data=csv_data,
        file_name="customeriq_filtered_customers.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# PAGE 5: SEGMENT PREDICTION
# ==========================================

elif page == "Segment Prediction":

    page_heading(
        "Customer Segment Prediction",
        "Use the trained K-Means model to identify the segment of a new customer."
    )

    st.markdown(
        """
        <div class="prediction-help">
            <p>
                Enter a customer's annual income and spending score.
                The trained model will predict the closest customer segment.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        new_income = st.number_input(
            "Annual Income (k$)",
            min_value=0.0,
            max_value=200.0,
            value=50.0,
            step=1.0
        )

    with col2:
        new_spending = st.number_input(
            "Spending Score (1-100)",
            min_value=1.0,
            max_value=100.0,
            value=50.0,
            step=1.0
        )

    if st.button(
        "Predict Customer Segment",
        use_container_width=True
    ):

        try:
            input_data = pd.DataFrame(
                [[new_income, new_spending]],
                columns=features
            )

            scaled_input = scaler.transform(input_data)

            predicted_cluster = int(
                model.predict(scaled_input)[0]
            ) + 1

            predicted_segment = SEGMENT_NAMES.get(
                predicted_cluster,
                f"Cluster {predicted_cluster}"
            )

            color = SEGMENT_COLORS.get(
                predicted_segment,
                BLUE
            )

            st.markdown("---")
            st.subheader("Prediction Result")

            # Native Streamlit components: no raw HTML displayed
            with st.container(border=True):

                st.caption("PREDICTED CUSTOMER SEGMENT")

                st.markdown(
                    f"<h2 style='color:#000000 !important;'>{predicted_segment}</h2>",
                    unsafe_allow_html=True
                )

                st.caption(f"Cluster {predicted_cluster}")

            st.markdown("### Suggested Business Strategy")

            st.info(
                RECOMMENDATIONS.get(
                    predicted_segment,
                    "Review customer behaviour and create a suitable marketing strategy."
                )
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ==========================================
# PAGE 6: BUSINESS INSIGHTS
# ==========================================

elif page == "Business Insights":

    page_heading(
        "Business Insights & Recommendations",
        "Convert customer segmentation results into practical marketing strategies."
    )

    for _, row in profile.iterrows():

        segment = row["Segment"]
        color = SEGMENT_COLORS.get(segment, BLUE)

        recommendation = RECOMMENDATIONS.get(
            segment,
            "Analyze customer behaviour and prepare a targeted marketing strategy."
        )

        # Native Streamlit card: avoids raw HTML tag display
        with st.container(border=True):

            st.markdown(
                f"### :{ 'green' if segment == 'Average Customers' else 'violet' if segment == 'Premium Customers' else 'blue' if segment == 'High Potential Customers' else 'orange' if segment == 'Careful Spenders' else 'red' }[{segment}]"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown(
                    f"**Customers:** {int(row['Customers'])}"
                )
                st.markdown(
                    f"**Average Age:** {row['Average_Age']:.1f}"
                )

            with col2:
                st.markdown(
                    f"**Average Income:** ${row['Average_Income']:.1f}k"
                )
                st.markdown(
                    f"**Average Spending:** {row['Average_Spending']:.1f}"
                )

            st.markdown("**Recommended Strategy**")
            st.write(recommendation)

    st.markdown("### Overall Business Observations")

    largest_segment = profile.loc[profile["Customers"].idxmax()]
    highest_spending = profile.loc[profile["Average_Spending"].idxmax()]
    highest_income = profile.loc[profile["Average_Income"].idxmax()]

    st.success(
        f"Largest customer group: {largest_segment['Segment']} "
        f"({int(largest_segment['Customers'])} customers)."
    )

    st.info(
        f"Highest average spending group: {highest_spending['Segment']} "
        f"({highest_spending['Average_Spending']:.1f} spending score)."
    )

    st.warning(
        f"Highest average income group: {highest_income['Segment']} "
        f"(${highest_income['Average_Income']:.1f}k)."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#40566D; font-size:12px; padding:10px;">
        CustomerIQ | Customer Segmentation & Analytics
        <br>
        Built using Python, Streamlit, Plotly and Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
