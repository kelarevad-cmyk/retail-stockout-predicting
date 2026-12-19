from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / 'results'
METRICS_PATH = RESULTS_DIR / 'metrics.csv'


def split_and_scale(X, y, test_size=0.25, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_model(y_true, y_pred, y_prob=None, name='model', verbose=True):
    metrics = {
        'model': name,
        'accuracy': round(accuracy_score(y_true, y_pred), 3),
        'precision': round(precision_score(y_true, y_pred), 3),
        'recall': round(recall_score(y_true, y_pred), 3),
        'f1': round(f1_score(y_true, y_pred), 3),
    }
    if verbose:
        print(f"--- {name} ---")
        for k, v in metrics.items():
            if k != 'model':
                print(f"{k}: {v}")
        print()
    return metrics


def save_metrics(metrics_dict: dict, path: Path = METRICS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([metrics_dict])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, new_row], ignore_index=True)
    else:
        df = new_row
    df.to_csv(path, index=False)
    print(f"Метрики сохранены: {path}")