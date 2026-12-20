# Hybrid MLP + Q-Learning for Intrusion Detection

CICIDS2017, 30,725 samples, 14 features, MLP + RF + XGBoost + Q-Learning

## Install

```bash
pip install -r requirements.txt
```

## Run the model

```bash
python hybrid-mlp-qlearning-ids.py
```

## Run the dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser and display model accuracy, traffic distribution, the hybrid confusion matrix, Q-Learning values, classification metrics, predictions, and a CSV download.