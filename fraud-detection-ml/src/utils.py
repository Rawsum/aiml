import joblib
import matplotlib.pyplot as plt
from pathlib import Path

def ensure_dirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)

def save_model(obj, path):
    joblib.dump(obj, path)

def load_model(path):
    return joblib.load(path)

def plot_pr_curve(y_true, scores_dict, out_path):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    plt.figure(figsize=(8,6))
    for name, scores in scores_dict.items():
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
