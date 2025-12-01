import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
from src.preprocess import load_data, feature_target_split, train_test_smote, scale_time_amount
from src.utils import ensure_dirs, save_model
from src.config import RESULTS_DIR, RANDOM_STATE
from src.autoencoder import build_autoencoder, train_autoencoder
import tensorflow as tf

def train_models(data_path, out_dir):
    out_dir = Path(out_dir)
    MODELS_DIR = out_dir / "models"
    ensure_dirs(out_dir, MODELS_DIR)

    df = load_data(data_path)
    X, y = feature_target_split(df)
    X_train_res, X_test, y_train_res, y_test = train_test_smote(X, y)

    # Logistic Regression
    print("Training Logistic Regression...")
    log_clf = LogisticRegression(penalty="l2", C=1.0, solver="saga",
                                 max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1)
    log_clf.fit(X_train_res, y_train_res)
    save_model(log_clf, MODELS_DIR / "logistic_regression.joblib")

    # Random Forest
    print("Training Random Forest...")
    rf_clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)
    rf_clf.fit(X_train_res, y_train_res)
    save_model(rf_clf, MODELS_DIR / "random_forest.joblib")

    # Autoencoder (train on normal transactions)
    print("Training Autoencoder (on normal transactions only)...")
    from sklearn.model_selection import train_test_split
    X_full_train, X_full_test, y_full_train, y_full_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train_normal = X_full_train[y_full_train==0].values.astype("float32")
    input_dim = X_train_normal.shape[1]
    autoencoder = build_autoencoder(input_dim)
    train_autoencoder(autoencoder, X_train_normal)
    autoencoder.save(MODELS_DIR / "autoencoder_model")
    print("All models trained and saved to:", MODELS_DIR)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()
    train_models(args.data_path, args.out_dir)
