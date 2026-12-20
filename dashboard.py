from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier


st.set_page_config(
    page_title="Hybrid IDS Analytics",
    page_icon="🛡️",
    layout="wide",
)

DATA_PATH = Path(__file__).resolve().parent / "cicids2017_cleaned.csv"


@st.cache_resource(show_spinner=False)
def train_models():
    df = pd.read_csv(DATA_PATH)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    if "Attack Type" not in df.columns:
        raise KeyError("The dataset must contain an 'Attack Type' column")

    if len(df) > 30725:
        df, _ = train_test_split(
            df,
            train_size=30725,
            random_state=42,
            stratify=df["Attack Type"],
        )

    features = [c for c in df.columns if c != "Attack Type"][:14]
    X = df[features].to_numpy()
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Attack Type"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    class_counts = np.bincount(y_train)
    if class_counts.min() > 1:
        k_neighbors = min(5, int(class_counts.min()) - 1)
        X_train, y_train = SMOTE(
            random_state=42,
            k_neighbors=k_neighbors,
        ).fit_resample(X_train, y_train)

    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42,
    )
    mlp.fit(X_train, y_train)
    mlp_pred = mlp.predict(X_test)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)

    predictions = np.vstack([mlp_pred, rf_pred, xgb_pred]).T
    confidence = mlp.predict_proba(X_test).max(axis=1)

    q_table = np.zeros((10, 3))
    rng = np.random.default_rng(42)
    for i in range(len(y_test)):
        state = min(int(confidence[i] * 10), 9)
        action = rng.integers(3) if rng.random() < 0.1 else int(np.argmax(q_table[state]))
        reward = 1 if predictions[i, action] == y_test[i] else -1
        q_table[state, action] += 0.1 * (
            reward + 0.9 * np.max(q_table[state]) - q_table[state, action]
        )

    hybrid_pred = np.array([
        predictions[i, int(np.argmax(q_table[min(int(confidence[i] * 10), 9)]))]
        for i in range(len(y_test))
    ])

    accuracies = {
        "MLP": accuracy_score(y_test, mlp_pred),
        "Random Forest": accuracy_score(y_test, rf_pred),
        "XGBoost": accuracy_score(y_test, xgb_pred),
        "Hybrid": accuracy_score(y_test, hybrid_pred),
    }

    report = classification_report(
        y_test,
        hybrid_pred,
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    return {
        "df": df,
        "features": features,
        "encoder": encoder,
        "X_test": X_test,
        "y_test": y_test,
        "predictions": {
            "MLP": mlp_pred,
            "Random Forest": rf_pred,
            "XGBoost": xgb_pred,
            "Hybrid": hybrid_pred,
        },
        "accuracies": accuracies,
        "confusion": confusion_matrix(y_test, hybrid_pred),
        "classification_report": report,
        "q_table": q_table,
        "train_shape": X_train.shape,
    }


st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #172033, #202b43);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px;
    }
    [data-testid="stMetricLabel"] {color: #94a3b8;}
    [data-testid="stMetricValue"] {color: #f8fafc;}
    .hero {
        background: linear-gradient(110deg, #1e293b, #0f766e);
        border-radius: 18px;
        padding: 22px 26px;
        margin-bottom: 18px;
    }
    .hero h1 {color: white; margin: 0; font-size: 30px;}
    .hero p {color: #ccfbf1; margin: 6px 0 0 0;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🛡️ Hybrid IDS Analytics Dashboard</h1>
    <p>MLP + Random Forest + XGBoost + Q-Learning intrusion detection results</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Training models and preparing dashboard…"):
    results = train_models()

df = results["df"]
encoder = results["encoder"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Dataset Rows", f"{len(df):,}")
col2.metric("Features", len(results["features"]))
col3.metric("SMOTE Train Rows", f"{results['train_shape'][0]:,}")
col4.metric("Hybrid Accuracy", f"{results['accuracies']['Hybrid']:.2%}")

st.caption("The source contains 2.5M+ records; this dashboard uses a stratified 30,725-row project sample.")

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Model accuracy comparison")
    accuracy_df = pd.DataFrame(
        {"Model": list(results["accuracies"].keys()),
         "Accuracy": list(results["accuracies"].values())}
    )
    fig = px.bar(
        accuracy_df,
        x="Model",
        y="Accuracy",
        text=accuracy_df["Accuracy"].map(lambda value: f"{value:.2%}"),
        color="Model",
        color_discrete_sequence=["#38bdf8", "#818cf8", "#f472b6", "#34d399"],
    )
    fig.update_layout(
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        showlegend=False,
        height=360,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Traffic class distribution")
    class_counts = df["Attack Type"].value_counts().reset_index()
    class_counts.columns = ["Traffic Class", "Count"]
    fig = px.treemap(
        class_counts,
        path=["Traffic Class"],
        values="Count",
        color="Count",
        color_continuous_scale="Tealgrn",
    )
    fig.update_layout(
        height=360,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Hybrid model confusion matrix")
labels = list(encoder.classes_)
fig = go.Figure(go.Heatmap(
    z=results["confusion"],
    x=labels,
    y=labels,
    colorscale="Teal",
    text=results["confusion"],
    texttemplate="%{text}",
    hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
))
fig.update_layout(
    height=460,
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis_title="Predicted class",
    yaxis_title="Actual class",
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)

with left:
    st.subheader("Q-Learning table")
    q_df = pd.DataFrame(
        results["q_table"],
        index=[f"Confidence {i}-{i + 1}" for i in range(10)],
        columns=["MLP", "Random Forest", "XGBoost"],
    )
    fig = px.imshow(
        q_df,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        labels={"x": "Action", "y": "State", "color": "Q value"},
    )
    fig.update_layout(
        height=420,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Hybrid classification metrics")
    report = results["classification_report"]
    report_rows = []
    for class_name in labels:
        metrics = report.get(class_name, {})
        report_rows.append({
            "Class": class_name,
            "Precision": metrics.get("precision", 0),
            "Recall": metrics.get("recall", 0),
            "F1-score": metrics.get("f1-score", 0),
            "Support": int(metrics.get("support", 0)),
        })
    report_df = pd.DataFrame(report_rows)
    st.dataframe(
        report_df.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Test predictions")
selected_model = st.selectbox(
    "View predictions for",
    list(results["predictions"].keys()),
    index=3,
)
actual_names = encoder.inverse_transform(results["y_test"])
predicted_names = encoder.inverse_transform(results["predictions"][selected_model])
prediction_df = pd.DataFrame({
    "Actual": actual_names,
    "Predicted": predicted_names,
    "Result": np.where(actual_names == predicted_names, "Correct", "Incorrect"),
})
st.dataframe(prediction_df.head(500), use_container_width=True, hide_index=True)

csv = prediction_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download prediction results",
    csv,
    file_name="ids_predictions.csv",
    mime="text/csv",
)
