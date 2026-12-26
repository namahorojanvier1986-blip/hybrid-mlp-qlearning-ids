# hybrid-mlp-qlearning-ids

Hybrid MLP and Q-Learning Framework for Intrusion Detection - CICIDS2017
🚀 **Live Demo:** [Click here to open the App](https://hybrid-mlp-qlearning-ids.streamlit.app)

\## Final Paper Results - Table VII (Independent Validation)



Final validation uses \*\*independent 60/20/20 split\*\*:

\- 60% Train

\- 20% Validation (threshold tuning)

\- 20% Test (unseen, reported)



This avoids test-set leakage from threshold tuning.



\### Reproduce Table VII



```bash

python run\_60\_20\_20.py

```



This file reproduces \*\*Table VII\*\* of the paper.



\### Other files

\- `hybrid-mlp-qlearning-ids.py` - Original hybrid model

\- `train\_models.py` - Training baseline models

\- `dashboard.py` - Streamlit dashboard

