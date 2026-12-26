import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

df = pd.read_csv("cicids2017_cleaned.csv")
label_col = "Attack Type" if "Attack Type" in df.columns else df.columns[-1]
X = df.drop(columns=[label_col]).values
y = LabelEncoder().fit_transform(df[label_col].values)
X = X[:, :14]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

X_train_res, y_train_res = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_train_s, y_train)

mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, validation_fraction=0.10, n_iter_no_change=10, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric='mlogloss', random_state=42)
mlp.fit(X_train_res, y_train_res)
rf.fit(X_train_res, y_train_res)
xgb.fit(X_train_res, y_train_res)

Q = np.zeros((10, 3))
alpha, gamma, epsilon = 0.1, 0.9, 0.1
np.random.seed(42)
mlp_val_proba = mlp.predict_proba(X_val_s)
mlp_val_pred = mlp.predict(X_val_s)
rf_val_pred = rf.predict(X_val_s)
xgb_val_pred = xgb.predict(X_val_s)
for i in range(len(X_val_s)):
    state = min(int(10 * np.max(mlp_val_proba[i])), 9)
    action = np.random.randint(3) if np.random.rand() < epsilon else np.argmax(Q[state])
    preds = [mlp_val_pred[i], rf_val_pred[i], xgb_val_pred[i]]
    reward = 1 if preds[action] == y_val[i] else 0
    Q[state, action] += alpha * (reward + gamma * np.max(Q[state]) - Q[state, action])
print(Q)

mlp_test_proba = mlp.predict_proba(X_test_s)
mlp_test_pred = mlp.predict(X_test_s)
rf_test_pred = rf.predict(X_test_s)
xgb_test_pred = xgb.predict(X_test_s)
rf_acc = accuracy_score(y_test, rf_test_pred)
rf_f1 = f1_score(y_test, rf_test_pred, average='macro')
votes = [max(set([mlp_test_pred[i], rf_test_pred[i], xgb_test_pred[i]]), key=[mlp_test_pred[i], rf_test_pred[i], xgb_test_pred[i]].count) for i in range(len(X_test_s))]
vote_acc = accuracy_score(y_test, votes)
vote_f1 = f1_score(y_test, votes, average='macro')
hybrid_pred = []
for i in range(len(X_test_s)):
    state = min(int(10 * np.max(mlp_test_proba[i])), 9)
    action = np.argmax(Q[state])
    hybrid_pred.append([mlp_test_pred[i], rf_test_pred[i], xgb_test_pred[i]][action])
hybrid_acc = accuracy_score(y_test, hybrid_pred)
hybrid_f1 = f1_score(y_test, hybrid_pred, average='macro')
print("\n===== TABLE VII =====")
print(f"RF alone: Accuracy = {rf_acc*100:.2f}%, Macro-F1 = {rf_f1*100:.2f}%")
print(f"Hybrid Voting: Accuracy = {vote_acc*100:.2f}%, Macro-F1 = {vote_f1*100:.2f}%")
print(f"Hybrid Q-Learning (frozen): Accuracy = {hybrid_acc*100:.2f}%, Macro-F1 = {hybrid_f1*100:.2f}%")