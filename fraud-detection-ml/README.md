# Advanced Credit Card Fraud Detection (ML + DL)

This repository contains code to preprocess the Kaggle European credit card dataset, train & evaluate Logistic Regression, Random Forest, and an Autoencoder-based anomaly detector; produce evaluation plots; explain Random Forest predictions using SHAP; and deploy the Random Forest model using FastAPI.

## Repo structure
```
fraud-detection-ml/
├─ data/
│  └─ creditcard.csv                # (not included: add your CSV here)
├─ notebooks/
│  └─ 01_experiments.ipynb
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ utils.py
│  ├─ preprocess.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ autoencoder.py
│  ├─ explain.py
│  └─ deploy_fastapi.py
├─ results/
│  └─ (outputs saved here: models, plots, csvs)
├─ Dockerfile
├─ requirements.txt
├─ .gitignore
├─ README.md
└─ LICENSE
```

## Setup
1. Clone repo
2. Create virtualenv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Place `creditcard.csv` in `data/` (download from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Quick runs
- Train models:
  ```bash
  python src/train.py --data_path data/creditcard.csv --out_dir results
  ```

- Evaluate:
  ```bash
  python src/evaluate.py --data_path data/creditcard.csv --model_dir results/models --out_dir results
  ```

- Explain RandomForest with SHAP:
  ```bash
  python src/explain.py --model_path results/models/random_forest.joblib --data_path data/creditcard.csv --out_dir results/plots
  ```

- Run API locally (serves RandomForest):
  ```bash
  uvicorn src.deploy_fastapi:app --reload --host 0.0.0.0 --port 8000
  ```

## Notebook
Open `notebooks/01_experiments.ipynb` to run an interactive analysis.

## License
MIT
