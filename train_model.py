from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

try:
    from xgboost import XGBClassifier
    xgb_available = True
except Exception:
    xgb_available = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Outcomes-a.txt"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "icu_mortality_best_model.pkl"
RESULTS_PATH = MODEL_DIR / "model_results.csv"

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=",")

    df.columns = [
        c.strip()
         .replace("-", "_")
         .replace(" ", "_")
         .replace("/", "_")
         .replace("(", "")
         .replace(")", "")
        for c in df.columns
    ]

    target_col = "In_hospital_death"

    # Replace -1 with NaN only in feature columns
    feature_cols = [c for c in df.columns if c != target_col]
    df[feature_cols] = df[feature_cols].replace(-1, np.nan)

    df = df.drop_duplicates()

    # IMPORTANT: drop RecordID
    if "RecordID" in df.columns:
        df = df.drop(columns=["RecordID"])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    print("Final training features:")
    print(X.columns.tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = X.columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features)
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        )
    }

    if xgb_available:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        )

    results = []
    best_pipeline = None
    best_auc = -1
    best_name = None

    for name, model in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "ROC_AUC": auc
        })

        print(f"\n{name}")
        print(classification_report(y_test, y_pred, zero_division=0))

        if auc > best_auc:
            best_auc = auc
            best_pipeline = pipe
            best_name = name

    results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)

    print("\nBest model:", best_name)
    print(results_df)

    joblib.dump(best_pipeline, MODEL_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved results to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()