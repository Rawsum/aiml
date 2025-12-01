import argparse
from pathlib import Path
import joblib
import pandas as pd
import shap
from src.preprocess import load_data, feature_target_split, scale_time_amount
from src.utils import ensure_dirs
import matplotlib.pyplot as plt

def explain_rf(model_path, data_path, out_dir):
    out_dir = Path(out_dir)
    ensure_dirs(out_dir)
    df = load_data(data_path)
    X, y = feature_target_split(df)
    X_train = X.sample(frac=0.8, random_state=42)
    X_test = X.drop(X_train.index)
    X_train_scaled, X_test_scaled = scale_time_amount(X_train.copy(), X_test.copy())

    rf = joblib.load(model_path)

    explainer = shap.TreeExplainer(rf)
    background = X_train_scaled.sample(n=1000, random_state=42)
    test_sample = X_test_scaled.sample(n=200, random_state=42)

    shap_values = explainer.shap_values(test_sample)
    shap.summary_plot(shap_values, test_sample, show=False)
    plt.tight_layout()
    plt.savefig(Path(out_dir)/"shap_summary.png", dpi=200)
    plt.close()

    import numpy as np
    mean_abs_shap = np.abs(shap_values).mean(axis=1).mean(axis=0)
    top_idx = int(np.argmax(mean_abs_shap))
    top_feature = test_sample.columns[top_idx]
    shap.dependence_plot(top_feature, shap_values, test_sample, show=False)
    plt.tight_layout()
    plt.savefig(Path(out_dir)/f"shap_dependence_{top_feature}.png", dpi=200)
    plt.close()
    print("SHAP plots saved to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--out_dir", default="results/plots")
    args = parser.parse_args()
    explain_rf(args.model_path, args.data_path, args.out_dir)
