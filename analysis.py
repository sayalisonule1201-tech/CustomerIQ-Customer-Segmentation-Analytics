
import pandas as pd
from pathlib import Path

# ==========================================
# 1. DATASET PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Mall_Customers.csv"


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    # Remove unwanted spaces from column names
    df.columns = df.columns.str.strip()

    return df


# ==========================================
# 3. DATA CLEANING
# ==========================================

def clean_data(df):

    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Convert numeric columns into numeric format
    numeric_columns = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

        # Fill missing numeric values with median
        df[col] = df[col].fillna(df[col].median())

    # Handle missing Gender values
    df["Gender"] = df["Gender"].astype("string").str.strip()
    df["Gender"] = df["Gender"].fillna(
        df["Gender"].mode()[0]
    )

    return df


# ==========================================
# 4. DATASET INFORMATION
# ==========================================

def show_data_report(df):

    print("\n========== CUSTOMERIQ DATA REPORT ==========")

    print("\n1. Dataset Shape:")
    print(df.shape)

    print("\n2. First 5 Records:")
    print(df.head())

    print("\n3. Column Information:")
    print(df.info())

    print("\n4. Missing Values:")
    print(df.isnull().sum())

    print("\n5. Duplicate Records:")
    print(df.duplicated().sum())

    print("\n6. Statistical Summary:")
    print(df.describe())

    print("\n7. Gender Distribution:")
    print(df["Gender"].value_counts())

    print("\n========== REPORT COMPLETED ==========")


# ==========================================
# 5. RUN ANALYSIS
# ==========================================

if __name__ == "__main__":

    raw_data = load_data()

    cleaned_data = clean_data(raw_data)

    show_data_report(cleaned_data)



# ==========================================
# 6. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import plotly.express as px


def perform_eda(df):

    # 1. Age Distribution
    fig1 = px.histogram(
        df,
        x="Age",
        nbins=20,
        title="Customer Age Distribution",
        color_discrete_sequence=["#55C6B3"]
    )
    fig1.show()

    # 2. Annual Income Distribution
    fig2 = px.histogram(
        df,
        x="Annual Income (k$)",
        nbins=20,
        title="Annual Income Distribution",
        color_discrete_sequence=["#A78BFA"]
    )
    fig2.show()

    # 3. Spending Score Distribution
    fig3 = px.histogram(
        df,
        x="Spending Score (1-100)",
        nbins=20,
        title="Customer Spending Score Distribution",
        color_discrete_sequence=["#F5B85C"]
    )
    fig3.show()

    # 4. Income vs Spending Score
    fig4 = px.scatter(
        df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Gender",
        title="Annual Income vs Spending Score",
        color_discrete_map={
            "Female": "#A78BFA",
            "Male": "#55C6B3"
        },
        hover_data=["CustomerID", "Age"]
    )
    fig4.show()


# ==========================================
# 7. RUN EDA
# ==========================================

if __name__ == "__main__":

    raw_data = load_data()
    cleaned_data = clean_data(raw_data)

    perform_eda(cleaned_data)



# ==========================================
# 8. K-MEANS CUSTOMER SEGMENTATION
# ==========================================

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import plotly.graph_objects as go


def perform_segmentation(df):

    print("\n========== CUSTOMER SEGMENTATION ==========")

    # Select useful customer behaviour features
    features = [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]

    X = df[features]

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Test different cluster counts
    results = []

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_
        score = silhouette_score(X_scaled, labels)

        results.append({
            "Clusters": k,
            "Inertia": inertia,
            "Silhouette Score": score
        })

    results_df = pd.DataFrame(results)

    print("\nCluster Evaluation:")
    print(results_df.round(3).to_string(index=False))

    # Select candidate with highest silhouette score
    best_k = int(
        results_df.loc[
            results_df["Silhouette Score"].idxmax(),
            "Clusters"
        ]
    )

    print(f"\nSelected Number of Clusters: {best_k}")

    # Train final K-Means model
    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    cluster_labels = final_model.fit_predict(X_scaled)

    # Add customer segment labels
    segmented_df = df.copy()
    segmented_df["Cluster"] = cluster_labels + 1

    # Customer segment profile
    profile = segmented_df.groupby("Cluster").agg(
        Customer_Count=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).round(2)

    print("\nCustomer Segment Profile:")
    print(profile.to_string())

    # Save segmented dataset
    segmented_df.to_csv(
        BASE_DIR / "customer_segments.csv",
        index=False
    )

    # Save model and scaler together
    joblib.dump(
        {
            "model": final_model,
            "scaler": scaler,
            "features": features
        },
        BASE_DIR / "customeriq_model.pkl"
    )

    print("\nFiles saved successfully:")
    print("- customer_segments.csv")
    print("- customeriq_model.pkl")

    # ==========================================
    # ELBOW METHOD
    # ==========================================

    fig1 = px.line(
        results_df,
        x="Clusters",
        y="Inertia",
        markers=True,
        title="Elbow Method - Optimal Cluster Selection"
    )

    fig1.update_traces(
        line_color="#55C6B3",
        marker_size=10
    )

    fig1.show()

    # ==========================================
    # SILHOUETTE SCORE
    # ==========================================

    fig2 = px.line(
        results_df,
        x="Clusters",
        y="Silhouette Score",
        markers=True,
        title="Silhouette Score - Cluster Quality"
    )

    fig2.update_traces(
        line_color="#A78BFA",
        marker_size=10
    )

    fig2.show()

    # ==========================================
    # CUSTOMER CLUSTER VISUALIZATION
    # ==========================================

    fig3 = px.scatter(
        segmented_df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Cluster",
        hover_data=["CustomerID", "Gender", "Age"],
        title="Customer Segmentation - K-Means",
        color_discrete_sequence=[
            "#55C6B3",
            "#A78BFA",
            "#F5B85C",
            "#65A9F5",
            "#F472B6",
            "#F87171",
            "#A3E635"
        ]
    )

    # Add cluster centroids
    centers = scaler.inverse_transform(
        final_model.cluster_centers_
    )

    fig3.add_trace(
        go.Scatter(
            x=centers[:, 0],
            y=centers[:, 1],
            mode="markers",
            marker=dict(
                symbol="x",
                size=16,
                color="white",
                line=dict(width=3, color="#111827")
            ),
            name="Cluster Centers"
        )
    )

    fig3.show()

    return segmented_df, profile, final_model, scaler


# ==========================================
# 9. RUN CUSTOMER SEGMENTATION
# ==========================================

if __name__ == "__main__":

    data = clean_data(load_data())

    segmented_data, customer_profile, model, scaler = (
        perform_segmentation(data)
    )



# ==========================================
# 10. BUSINESS SEGMENT LABELS
# ==========================================

if __name__ == "__main__":

    segment_names = {
        1: "Average Customers",
        2: "Premium Customers",
        3: "High Potential Customers",
        4: "Careful Spenders",
        5: "Budget Customers"
    }

    segmented_data["Segment"] = (
        segmented_data["Cluster"].map(segment_names)
    )

    # Save updated customer dataset
    segmented_data.to_csv(
        BASE_DIR / "customer_segments.csv",
        index=False
    )

    print("\n========== BUSINESS INSIGHTS ==========")

    recommendations = {
        1: "Introduce loyalty programs and regular customer offers.",
        2: "Provide premium rewards and exclusive membership benefits.",
        3: "Offer affordable deals and personalized product recommendations.",
        4: "Use targeted promotions to encourage more purchases.",
        5: "Provide discounts and value-for-money product bundles."
    }

    for cluster, recommendation in recommendations.items():

        print(f"\n{segment_names[cluster]}")
        print(f"Recommendation: {recommendation}")

    print("\nUpdated customer_segments.csv successfully!")
