import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, precision_recall_curve, confusion_matrix, classification_report
from src.preprocess import load_data, feature_target_split, train_test_smote, scale_time_amount
from src.autoencoder import compute_reconstruction_error
from src.utils import ensure_dirs, plot_pr_curve
import tensorflow as tf

def evaluate_all(data_path, model_dir, out_dir):
    out_dir = Path(out_dir)
    ensure_dirs(out_dir, out_dir/"plots")

    df = load_data(data_path)
    X, y = feature_target_split(df)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train_scaled, X_test_scaled = scale_time_amount(X_train.copy(), X_test.copy())
    X_test_arr = X_test_scaled.values

    # Logistic Regression
    log_model = joblib.load(Path(model_dir)/"logistic_regression.joblib")
    y_scores_log = log_model.predict_proba(X_test_scaled)[:,1]
    y_pred_log = log_model.predict(X_test_scaled)
    print("Logistic Regression")
    print(classification_report(y_test, y_pred_log, digits=4))

    # Random Forest
    rf_model = joblib.load(Path(model_dir)/"random_forest.joblib")
    y_scores_rf = rf_model.predict_proba(X_test_scaled)[:,1]
    y_pred_rf = rf_model.predict(X_test_scaled)
    print("Random Forest")
    print(classification_report(y_test, y_pred_rf, digits=4))

    # Autoencoder
    ae = tf.keras.models.load_model(Path(model_dir)/"autoencoder_model")
    mse = compute_reconstruction_error(ae, X_test_arr)
    X_train_normal = X_train_scaled[y_train==0].values.astype("float32")
    val_recon = ae.predict(X_train_normal[:int(0.1*len(X_train_normal))])
    val_mse = np.mean(np.square(val_recon - X_train_normal[:int(0.1*len(X_train_normal))]), axis=1)
    threshold = np.percentile(val_mse, 95)
    y_pred_ae = (mse > threshold).astype(int)
    print("Autoencoder")
    print(classification_report(y_test, y_pred_ae, digits=4))

    scores = {"Logistic": y_scores_log, "RandomForest": y_scores_rf, "Autoencoder": mse}
    plot_pr_curve(y_test, scores, out_dir/"plots/pr_curve.png")

    def metrics(y_true, y_pred, probs=None):
        return {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "auprc": average_precision_score(y_true, probs) if probs is not None else None
        }
    summary = []
    summary.append({"model":"Logistic", **metrics(y_test, y_pred_log, y_scores_log)})
    summary.append({"model":"RandomForest", **metrics(y_test, y_pred_rf, y_scores_rf)})
    summary.append({"model":"Autoencoder", **metrics(y_test, y_pred_ae, mse)})
    pd.DataFrame(summary).to_csv(Path(out_dir)/"model_summary.csv", index=False)
    print("Evaluation complete. Results saved to:", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--model_dir", default="results/models")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()
    evaluate_all(args.data_path, args.model_dir, args.out_dir)
