# CustomerIQ – Customer Segmentation & Analytics

<h2 align="center">Intern ID: CIS1349</h2>

An interactive customer segmentation and analytics dashboard built using **Python, Machine Learning, K-Means Clustering, and Streamlit**.

## 🚀 Live Demo

[**View CustomerIQ Live App**](https://customeriq-customer-segmentation-analytics-iokdxcnw882aravoxkw.streamlit.app/)

## 📌 Project Overview

CustomerIQ is a machine learning-based analytics application that segments customers based on their annual income and spending score.

It helps businesses identify customer groups, analyze purchasing patterns, and generate data-driven marketing insights.

## ✨ Features

- **Overview Dashboard:** Key performance indicators and customer statistics.
- **Customer Analytics:** Explore customer demographics and spending patterns.
- **Customer Segmentation:** Visualize customer clusters using K-Means.
- **Customer Explorer:** Filter customers and download customer data.
- **Segment Prediction:** Predict customer segments using annual income and spending score.
- **Business Insights:** Segment-based marketing recommendations.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- K-Means Clustering
- Plotly
- Streamlit
- Joblib

## 📊 Machine Learning Model

- **Algorithm:** K-Means Clustering
- **Number of Clusters:** 5
- **Features:** Annual Income and Spending Score
- **Silhouette Score:** Approximately 0.555

### Identified Customer Segments

1. Average Customers
2. Premium Customers
3. High Potential Customers
4. Careful Spenders
5. Budget Customers

## 📂 Project Structure

```text
CustomerIQ/
├── app.py
├── analysis.py
├── Mall_Customers.csv
├── customer_segments.csv
├── customeriq_model.pkl
├── requirements.txt
├── README.md
└── images/
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/sayalisonule1201-tech/customeriq-customer-segmentation-analytics.git
```

**2. Navigate to the project directory**

```bash
cd customeriq-customer-segmentation-analytics
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## 🎯 Project Objective

The main objective of CustomerIQ is to help businesses understand customer behavior, identify valuable customer segments, improve marketing strategies, and make better business decisions using machine learning and data analytics.

## 👩‍💻 Developed With

Python | Machine Learning | Data Analytics | Streamlit
