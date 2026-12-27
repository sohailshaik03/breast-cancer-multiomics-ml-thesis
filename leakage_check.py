"""Separate the two 2026 corrections: where the scaler is fitted, and how the data is split.

BRCA.py changed two things at once compared with the 2024 thesis script:
the scaler is fitted on the training samples only (removing data leakage),
and the train/test split is stratified by vital.status. This script runs every
combination of the two, with the 2026 models, settings and random seed
unchanged, so the effect of each change can be seen on its own.

Output: results/leakage_check.csv
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

data = pd.read_csv(PROJECT_DIR / "data.csv").dropna()
X = data.drop("vital.status", axis=1)
y = data["vital.status"]


def make_models():
    """The same four models and settings as BRCA.py."""
    return {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(100,), max_iter=500, random_state=42
        ),
        "SVM": SVC(kernel="linear", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=42
        ),
    }


def prepare(stratified, scaler_on_training_only):
    """Split and scale the data in one of the four ways compared here.

    The 2024 script scaled all 705 samples first and then split the scaled
    array. The split indices depend only on the number of samples and the
    seed, so splitting the unscaled data with the same seed selects exactly
    the same test patients.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if stratified else None
    )
    scaler = StandardScaler()
    if scaler_on_training_only:
        scaler.fit(X_train)
    else:
        scaler.fit(X)  # the 2024 leak: test samples shape the scaling
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


rows = []
for stratified in (False, True):
    for scaler_on_training_only in (False, True):
        X_train, X_test, y_train, y_test = prepare(stratified, scaler_on_training_only)
        for model_name, model in make_models().items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            if isinstance(model, SVC):
                scores = model.decision_function(X_test)
            else:
                scores = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
            rows.append(
                {
                    "split": "stratified" if stratified else "random",
                    "scaler_fitted_on": (
                        "training samples only"
                        if scaler_on_training_only
                        else "all samples (leak)"
                    ),
                    "model": model_name,
                    "test_class_1": int((y_test == 1).sum()),
                    "accuracy": accuracy_score(y_test, y_pred),
                    "class_1_recall": recall_score(y_test, y_pred, pos_label=1),
                    "roc_auc": roc_auc_score(y_test, scores),
                }
            )
            print(rows[-1])

results = pd.DataFrame(rows)
results.to_csv(OUTPUT_DIR / "leakage_check.csv", index=False)

# The effect of the leak alone: same split, scaler fitted on all samples or on training only.
paired = results.pivot_table(
    index=["split", "model"], columns="scaler_fitted_on", values=["accuracy", "roc_auc"]
)
for metric in ("accuracy", "roc_auc"):
    change = (
        paired[(metric, "training samples only")] - paired[(metric, "all samples (leak)")]
    ).abs()
    print(f"Largest change in {metric} from fixing the leak alone: {change.max():.4f}")
print(f"Saved {OUTPUT_DIR / 'leakage_check.csv'}")
