"""
University Admission Prediction Dashboard
-------------------------------------------
Run with:
    pip install streamlit numpy pandas matplotlib seaborn scikit-learn
    streamlit run admission_dashboard.py

This opens automatically at http://localhost:8501 in your browser.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# -----------------------------------------------------------------
# Page config (must be first Streamlit command)
# -----------------------------------------------------------------
st.set_page_config(
    page_title="University Admission Predictor",
    page_icon="🎓",
    layout="wide",
)

# -----------------------------------------------------------------
# Sidebar - Navigation Menu
# -----------------------------------------------------------------
st.sidebar.title("🎓 Admission Dashboard")
menu = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Data Overview", "📈 Visualizations", "🤖 Model Training", "🔮 Predict"],
)

st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("Upload adm_data.csv", type=["csv"])


# -----------------------------------------------------------------
# Cached data loader
# -----------------------------------------------------------------
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()  # remove trailing spaces like 'Chance of Admit '
    return df


def find_column(df, target):
    """Find the actual column name matching `target`, ignoring case/spacing/dots."""
    target_norm = target.strip().lower().replace(".", "").replace("_", " ")
    for col in df.columns:
        col_norm = col.strip().lower().replace(".", "").replace("_", " ")
        if col_norm == target_norm:
            return col
    return None


def resolve_columns(df, targets):
    """Resolve a list of expected column names to actual df column names.
    Returns (resolved_list, missing_list)."""
    resolved, missing = [], []
    for t in targets:
        found = find_column(df, t)
        if found is None:
            missing.append(t)
        else:
            resolved.append(found)
    return resolved, missing


if uploaded_file is not None:
    dataframe = load_data(uploaded_file)
elif menu != "🏠 Home":
    st.warning("⬅️ Please upload 'adm_data.csv' from the sidebar to continue.")
    st.stop()
else:
    dataframe = None

EXPECTED_FEATURES = ["TOEFL Score", "CGPA", "University Rating", "GRE Score", "Research"]
EXPECTED_TARGET = "Chance of Admit"

if dataframe is not None:
    resolved_features, missing_features = resolve_columns(dataframe, EXPECTED_FEATURES)
    resolved_target, missing_target = resolve_columns(dataframe, [EXPECTED_TARGET])
    if missing_features or missing_target:
        st.error(
            "⚠️ Could not find these expected columns in your CSV: "
            f"{missing_features + missing_target}\n\n"
            f"Your CSV actually has these columns: {list(dataframe.columns)}\n\n"
            "Please check spelling/spacing in adm_data.csv, or update EXPECTED_FEATURES "
            "/ EXPECTED_TARGET at the top of the script to match."
        )
        st.stop()
    TARGET_COL = resolved_target[0]


# -----------------------------------------------------------------
# HOME PAGE
# -----------------------------------------------------------------
if menu == "🏠 Home":
    st.title("🎓 University Admission Prediction Dashboard")
    st.markdown(
        """
        Welcome! This dashboard predicts a student's **Chance of Admit**
        using GRE Score, TOEFL Score, CGPA, University Rating and Research
        experience, powered by a **Linear Regression** model.

        ### Features available in the sidebar:
        - 📊 **Data Overview** — preview data, missing values, statistics
        - 📈 **Visualizations** — correlation heatmap, distributions, rating vs CGPA
        - 🤖 **Model Training** — train the model and see evaluation metrics
        - 🔮 **Predict** — enter your own scores to get a prediction

        👉 Start by uploading your `adm_data.csv` file from the sidebar.
        """
    )
    if uploaded_file is not None:
        st.success("File uploaded! Use the sidebar menu to explore features.")

# -----------------------------------------------------------------
# DATA OVERVIEW PAGE
# -----------------------------------------------------------------
elif menu == "📊 Data Overview":
    st.title("📊 Data Overview")

    st.subheader("Preview")
    st.dataframe(dataframe.head())

    st.subheader("Shape & Info")
    col1, col2 = st.columns(2)
    col1.metric("Rows", dataframe.shape[0])
    col2.metric("Columns", dataframe.shape[1])

    st.subheader("Missing Values")
    st.dataframe(dataframe.isnull().sum().rename("Missing Count"))

    st.subheader("Statistical Summary")
    st.dataframe(dataframe.describe())

# -----------------------------------------------------------------
# VISUALIZATIONS PAGE
# -----------------------------------------------------------------
elif menu == "📈 Visualizations":
    st.title("📈 Visualizations")

    st.subheader("University Rating vs CGPA (sum)")
    campaign = dataframe.groupby("University Rating").sum(numeric_only=True)["CGPA"]
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    campaign.plot.bar(ax=ax1)
    ax1.set_title("Rating of University according to CGPA")
    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sns.heatmap(dataframe.corr(numeric_only=True), annot=True, cmap="rocket", ax=ax2)
    ax2.set_title("Correlation between the data")
    st.pyplot(fig2)

    st.subheader("Histograms")
    fig3 = dataframe.hist(bins=30, figsize=(12, 10))
    st.pyplot(plt.gcf())

# -----------------------------------------------------------------
# MODEL TRAINING PAGE
# -----------------------------------------------------------------
elif menu == "🤖 Model Training":
    st.title("🤖 Model Training & Evaluation")

    feature_cols = resolved_features
    target_col = TARGET_COL

    x = dataframe[feature_cols]
    y = dataframe[target_col]

    test_size = st.slider("Test set size (%)", 10, 40, 25) / 100

    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=42
    )

    lm = LinearRegression()
    lm.fit(X_train, y_train)
    y_pred = lm.predict(X_test)

    # Save model in session state so Predict page can reuse it
    st.session_state["model"] = lm
    st.session_state["feature_cols"] = feature_cols

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("R2 Score (full data)", f"{lm.score(x, y):.3f}")
    col2.metric("MAE", f"{metrics.mean_absolute_error(y_test, y_pred):.4f}")
    col3.metric("MSE", f"{metrics.mean_squared_error(y_test, y_pred):.4f}")
    col4.metric(
        "RMSE", f"{np.sqrt(metrics.mean_squared_error(y_test, y_pred)):.4f}"
    )

    st.subheader("Residual Distribution (Actual - Predicted)")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(y_test - y_pred, bins=30, kde=True, ax=ax)
    ax.set_title("Residuals")
    st.pyplot(fig)

    st.subheader("Model Coefficients")
    coef_df = pd.DataFrame({"Feature": feature_cols, "Coefficient": lm.coef_})
    st.dataframe(coef_df)

# -----------------------------------------------------------------
# PREDICT PAGE
# -----------------------------------------------------------------
elif menu == "🔮 Predict":
    st.title("🔮 Predict Chance of Admit")

    if "model" not in st.session_state:
        st.info("Train the model first from the '🤖 Model Training' page.")
        st.stop()

    lm = st.session_state["model"]

    col1, col2 = st.columns(2)
    with col1:
        gre = st.number_input("GRE Score", 260, 340, 320)
        toefl = st.number_input("TOEFL Score", 0, 120, 110)
        cgpa = st.number_input("CGPA", 0.0, 10.0, 8.5, step=0.01)
    with col2:
        rating = st.selectbox("University Rating", [1, 2, 3, 4, 5])
        research = st.selectbox("Research Experience", [0, 1])

    if st.button("Predict"):
        trained_feature_cols = st.session_state["feature_cols"]
        # Build a dict keyed by the ORIGINAL expected names, then reorder/rename
        # to match whatever the actual CSV columns were (trained_feature_cols).
        values_by_expected_name = {
            "TOEFL Score": toefl,
            "CGPA": cgpa,
            "University Rating": rating,
            "GRE Score": gre,
            "Research": research,
        }
        row = [values_by_expected_name[name] for name in EXPECTED_FEATURES]
        input_df = pd.DataFrame([row], columns=trained_feature_cols)
        prediction = lm.predict(input_df)[0]
        st.success(f"🎯 Predicted Chance of Admit: **{prediction:.2%}**")
