import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

# Same logic as dashboard.py train_models(), but without Streamlit
# This keeps numbers 100% identical to your submitted paper
DATA_PATH = Path("cicids2017_cleaned.csv")

print("Saving results... please wait a few minutes, only once")
df = pd.read_csv(DATA_PATH)
df = df.replace([np.inf, -np.inf], np.nan).dropna()

if len(df) > 30725:
    df, _ = train_test_split(df, train_size=30725, random_state=42, stratify=df["Attack Type"])

features = [c for c in df.columns if c != "Attack Type"][:14]
X = df[features].to_numpy()
encoder = LabelEncoder()
y = encoder.fit_transform(df["Attack Type"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

class_counts = np.bincount(y_train)
if class_counts.min() > 1:
    k_neighbors = min(5, int(class_counts.min()) - 1)
    X_train, y_train = SMOTE(random_state=42, k_neighbors=k_neighbors).fit_resample(X_train, y_train)

mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", max_iter=300, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, random_state=42)
mlp.fit(X_train, y_train)
mlp_pred = mlp.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", n_jobs=-1, random_state=42)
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
    q_table[state, action] += 0.1 * (reward + 0.9 * np.max(q_table[state]) - q_table[state, action])

hybrid_pred = np.array([predictions[i, int(np.argmax(q_table[min(int(confidence[i] * 10), 9)]))] for i in range(len(y_test))])

accuracies = {
    "MLP": accuracy_score(y_test, mlp_pred),
    "Random Forest": accuracy_score(y_test, rf_pred),
    "XGBoost": accuracy_score(y_test, xgb_pred),
    "Hybrid": accuracy_score(y_test, hybrid_pred),
}

report = classification_report(y_test, hybrid_pred, target_names=encoder.classes_, output_dict=True, zero_division=0)

results = {
    "df": df,
    "features": features,
    "encoder": encoder,
    "X_test": X_test,
    "y_test": y_test,
    "predictions": {"MLP": mlp_pred, "Random Forest": rf_pred, "XGBoost": xgb_pred, "Hybrid": hybrid_pred},
    "accuracies": accuracies,
    "confusion": confusion_matrix(y_test, hybrid_pred),
    "classification_report": report,
    "q_table": q_table,
    "train_shape": X_train.shape,
}

with open("dashboard_results.pkl", "wb") as f:
    pickle.dump(results, f)

print("Done! File dashboard_results.pkl has been saved")
print("Accuracies:", accuracies)