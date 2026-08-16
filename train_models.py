"""
ML Assignment 2 - Steel Plate Fault Classification

This script:
1. Loads the Steel Plates Faults dataset from the UCI repository.
2. Prepares the 27 input features and seven target classes.
3. Splits the data into training, validation and test sets.
4. Trains five classification models.
5. Evaluates the models using Accuracy, AUC, Precision, Recall, F1 and MCC.
6. Selects the best model using validation weighted F1.
7. Evaluates all models on the final held-out test dataset.
8. Saves trained models, data partitions and evaluation results.
"""


from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score
)

RANDOM_STATE = 1837
BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"

MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

FEATURE_NAMES = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas",
    "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity",
    "Minimum_of_Luminosity", "Maximum_of_Luminosity", "Length_of_Conveyer",
    "TypeOfSteel_A300", "TypeOfSteel_A400", "Steel_Plate_Thickness",
    "Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index",
    "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index", "LogOfAreas",
    "Log_X_Index", "Log_Y_Index", "Orientation_Index", "Luminosity_Index",
    "SigmoidOfAreas"
]

CLASS_NAMES = [
    "Pastry", "Z_Scratch", "K_Scratch", "Stains",
    "Dirtiness", "Bumps", "Other_Faults"
]

def load_uci_data():
    dataset = fetch_ucirepo(id=198)
    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()

     # Convert the seven one-hot encoded target columns into a single class label.
    if isinstance(y_raw, pd.DataFrame) and y_raw.shape[1] > 1:
        y = y_raw[CLASS_NAMES].idxmax(axis=1)
    else:
        y = y_raw.iloc[:, 0].copy()
        if pd.api.types.is_numeric_dtype(y):
            y = y.astype(int).map(
                {i + 1: name for i, name in enumerate(CLASS_NAMES)}
            )
        else:
            y = y.astype(str).str.strip()

    # Keep the 27 independent variables required for the classification task.
    X = X.iloc[:, :27].copy()
    X.columns = FEATURE_NAMES
    X = X.apply(pd.to_numeric, errors="coerce")
    # Remove rows containing missing feature values or missing target labels.
    clean = X.notna().all(axis=1) & y.notna()   
    X = X.loc[clean].reset_index(drop=True)
    y = y.loc[clean].reset_index(drop=True)

    return X, y

def metric_row(name, model, X, y):
    # Generate class predictions and class probabilities for evaluation.
    pred = model.predict(X)
    proba = model.predict_proba(X)

    try:
        auc = roc_auc_score(
            y, proba, multi_class="ovr", average="weighted",
            labels=list(model.classes_)
        )
    except ValueError:
        auc = np.nan

    return {
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "AUC": auc,
        "Precision": precision_score(y, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y, pred, average="weighted", zero_division=0),
        "F1": f1_score(y, pred, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(y, pred)
    }

def main():
    X, y = load_uci_data()

    # First split: 70% training, 30% temporary.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE
    )

     #Split the temporary data equally into approximately 15% validation and 15% test data.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    # Save the three partitions explicitly.
    pd.concat([X_train, y_train.rename("target")], axis=1).to_csv(
        DATA_DIR / "train_data.csv", index=False
    )
    pd.concat([X_val, y_val.rename("target")], axis=1).to_csv(
        DATA_DIR / "validation_data.csv", index=False
    )
    pd.concat([X_test, y_test.rename("target")], axis=1).to_csv(
        DATA_DIR / "test_data.csv", index=False
    )

    split_summary = pd.DataFrame([
        ["Training", len(X_train), len(X_train) / len(X)],
        ["Validation", len(X_val), len(X_val) / len(X)],
        ["Test", len(X_test), len(X_test) / len(X)]
    ], columns=["Partition", "Rows", "Share"])
    split_summary.to_csv(RESULTS_DIR / "split_summary.csv", index=False)

    class_distribution = (
        pd.DataFrame({"target": y})
        .value_counts()
        .rename("count")
        .reset_index()
    )
    class_distribution.to_csv(
        RESULTS_DIR / "class_distribution.csv", index=False
    )

    models = {
        "Logistic_Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=0.7,
                max_iter=3000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=RANDOM_STATE
            ))
        ]),
        "Decision_Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),
        "kNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=9,
                weights="distance",
                p=2
            ))
        ]),
        "Naive_Bayes": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ]),
        "Random_Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=450,
                max_depth=18,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
    }

    # Phase 1: validation comparison.
    validation_rows = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        row = metric_row(name, model, X_val, y_val)
        row["Training_Time_Seconds"] = elapsed
        validation_rows.append(row)

    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(
        RESULTS_DIR / "validation_results.csv", index=False
    )

    # Phase 2: refit each model using training + validation.
    X_train_final = pd.concat([X_train, X_val])
    y_train_final = pd.concat([y_train, y_val])

    test_rows = []
    for name, model in models.items():
        model.fit(X_train_final, y_train_final)
        row = metric_row(name, model, X_test, y_test)
        test_rows.append(row)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(RESULTS_DIR / "test_results.csv", index=False)

    # Select the overall winner using validation F1, not the final test set.
    winner = (
        validation_df.sort_values(
            ["F1", "MCC", "AUC"],
            ascending=False
        ).iloc[0]["Model"]
    )

    metadata = {
        "dataset": "Steel Plates Faults",
        "source": "UCI Machine Learning Repository",
        "uci_id": 198,
        "instances": int(len(X)),
        "features": int(X.shape[1]),
        "classes": CLASS_NAMES,
        "split": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test))
        },
        "random_state": RANDOM_STATE,
        "winner_selected_from": "validation weighted F1",
        "overall_winner": winner
    }

    (MODEL_DIR / "feature_names.json").write_text(
        json.dumps(FEATURE_NAMES, indent=2)
    )
    (MODEL_DIR / "class_names.json").write_text(
        json.dumps(CLASS_NAMES, indent=2)
    )
    (RESULTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\n=== Dataset ===")
    print(f"Rows: {len(X)} | Features: {X.shape[1]} | Classes: {len(CLASS_NAMES)}")
    print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")

    print("\n=== Validation Results ===")
    print(validation_df.round(4).to_string(index=False))

    print("\n=== Final Held-out Test Results ===")
    print(test_df.round(4).to_string(index=False))

    print(f"\nOverall winner selected using validation F1: {winner}")
    print("\nSaved models to:", MODEL_DIR)
    print("Saved data partitions to:", DATA_DIR)
    print("Saved results to:", RESULTS_DIR)

if __name__ == "__main__":
    main()
