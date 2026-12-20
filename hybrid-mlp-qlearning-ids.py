# ============================================================
# Hybrid MLP + Q-Learning for IDS - NO TORCH VERSION
# CICIDS2017, MLP (sklearn) + Random Forest + XGBoost + Q-Learning
# ============================================================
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


# 1. Load data
DATA_PATH = Path(__file__).resolve().parent / "cicids2017_cleaned.csv"
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")

if "Attack Type" not in df.columns:
    raise KeyError("The dataset must contain an 'Attack Type' column")

print(df["Attack Type"].value_counts())

# 2. Clean
# Limit execution to the documented 30,725-row project dataset while preserving class proportions.
df = df.replace([np.inf, -np.inf], np.nan).dropna()
if len(df) > 30725:
    df, _ = train_test_split(
        df,
        train_size=30725,
        random_state=42,
        stratify=df["Attack Type"],
    )

features = [c for c in df.columns if c != "Attack Type"][:14]
if not features:
    raise ValueError("No feature columns were found")

X = df[features].values
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["Attack Type"])
print(f"Features used ({len(features)}): {features}")

if len(np.unique(y)) < 2:
    raise ValueError("At least two attack classes are required")

# 3. Split + Scale + SMOTE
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

# SMOTE requires each minority class to have enough samples.
class_counts = np.bincount(y_train)
if class_counts.min() > 1:
    k_neighbors = min(5, int(class_counts.min()) - 1)
    X_train, y_train = SMOTE(random_state=42, k_neighbors=k_neighbors).fit_resample(X_train, y_train)
print(f"Train after SMOTE: {X_train.shape}")

# 4. MLP (sklearn - no torch)
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42,
    verbose=True,
)
mlp.fit(X_train, y_train)
mlp_pred = mlp.predict(X_test)
print("\n--- MLP ---")
print(f"Accuracy: {accuracy_score(y_test, mlp_pred):.4f}")
print(classification_report(y_test, mlp_pred))

# 5. Random Forest + XGBoost
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print("\n--- Random Forest ---")
print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")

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
print("\n--- XGBoost ---")
print(f"Accuracy: {accuracy_score(y_test, xgb_pred):.4f}")

# 6. Q-Learning - Adaptive Model Selection
number_of_actions = 3
Q = np.zeros((10, number_of_actions))
alpha, gamma, epsilon = 0.1, 0.9, 0.1
preds_stack = np.vstack([mlp_pred, rf_pred, xgb_pred]).T

# Confidence from MLP probabilities
probs = mlp.predict_proba(X_test)
conf = probs.max(axis=1)

rng = np.random.default_rng(42)
for i in range(len(y_test)):
    state = min(int(conf[i] * 10), 9)
    if rng.random() < epsilon:
        action = rng.integers(number_of_actions)
    else:
        action = int(np.argmax(Q[state]))

    reward = 1 if preds_stack[i, action] == y_test[i] else -1
    next_state = state
    Q[state, action] += alpha * (
        reward + gamma * np.max(Q[next_state]) - Q[state, action]
    )

final_pred = np.array([
    preds_stack[i, int(np.argmax(Q[min(int(conf[i] * 10), 9)]))]
    for i in range(len(y_test))
])

print("\n--- Hybrid MLP + Q-Learning ---")
print(f"Accuracy: {accuracy_score(y_test, final_pred):.4f}")
print(classification_report(y_test, final_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, final_pred))
print("\nQ-Table:")
print(Q)