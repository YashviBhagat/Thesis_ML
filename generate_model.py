"""
generate_model.py
=================

This script trains machine‑learning models on the provided high‑entropy alloy
stress–strain dataset and persists the resulting pipelines to disk.  The
dataset is assumed to be stored in the same directory as this script in a
single JSON file (e.g. ``combined_papers.json``).  Running this script will
produce a ``model.pkl`` file containing two fitted pipelines:

* ``composition`` – predicts the alloy composition label (e.g. "Co20-Cr20-Fe20-Mn20-Ni20")
  from the engineered numeric features and text.
* ``condition`` – predicts a coarse experimental condition category (e.g.
  "cryogenic_temp", "low_rate", etc.).  The categories are defined in the
  ``categorize_condition`` function.

These pipelines include preprocessing of numeric and textual data.  See
``model_training_and_prediction.py`` for details on the feature engineering
steps.  The training accuracy is printed upon completion.

Usage:

    python generate_model.py

The resulting ``model.pkl`` file can be consumed by ``predict_gui.py`` to
provide an interactive prediction interface.
"""

import os
import json
import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

# Import helper functions from the training script
from model_training_and_prediction import (
    find_json_file,
    load_dataset,
    parse_condition_label,
    categorize_condition,
    extract_numeric_features,
    build_preprocessor,
    _to_dense_matrix,
)


def train_and_save_models(output_path: str = "model.pkl") -> Dict[str, Pipeline]:
    """Train composition and condition classifiers and save to a pickle file.

    Parameters
    ----------
    output_path : str
        Path where the trained model dictionary will be saved.

    Returns
    -------
    dict
        A dictionary with keys ``composition`` and ``condition`` mapping to
        fitted pipelines.
    """
    # Locate the JSON dataset
    json_path = find_json_file()
    print(f"Loading dataset from {json_path}...")
    df = load_dataset(json_path)
    print(f"Loaded {len(df)} curves. Training models...")

    # Identify numeric feature columns (exclude labels and text)
    excluded = {
        "text",
        "comp_label",
        "condition_label",
        "parsed_condition_label",
        "condition_category",
        "combined_label",
    }
    numeric_cols = [col for col in df.columns if col not in excluded]

    # Preprocessor shared by all models
    preprocessor = build_preprocessor(text_col="text", numeric_cols=numeric_cols)

    # Split once for both classifiers to avoid data leakage
    X = df[["text"] + numeric_cols]
    y_comp = df["comp_label"]
    y_cond = df["condition_category"]

    X_train, X_test, y_comp_train, y_comp_test, y_cond_train, y_cond_test = train_test_split(
        X,
        y_comp,
        y_cond,
        test_size=0.2,
        random_state=42,
    )

    # Composition classifier
    clf_comp = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.1,
        max_iter=500,
        random_state=42,
    )
    comp_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("to_dense", FunctionTransformer(_to_dense_matrix)),
        ("classifier", clf_comp),
    ])
    comp_pipeline.fit(X_train, y_comp_train)
    comp_acc = accuracy_score(y_comp_test, comp_pipeline.predict(X_test))
    print(f"Composition classifier accuracy: {comp_acc:.4f}")

    # Condition classifier
    clf_cond = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.1,
        max_iter=500,
        random_state=123,
    )
    cond_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("to_dense", FunctionTransformer(_to_dense_matrix)),
        ("classifier", clf_cond),
    ])
    cond_pipeline.fit(X_train, y_cond_train)
    cond_acc = accuracy_score(y_cond_test, cond_pipeline.predict(X_test))
    print(f"Condition classifier accuracy: {cond_acc:.4f}")


    # 🔍 Print all feature names used for training
    try:
        feature_names = comp_pipeline.named_steps["preprocessor"].get_feature_names_out()
        print("\n[INFO] Total features fed into the model:", len(feature_names))
        for name in feature_names:
            print("  ", name)
    except Exception as e:
        print("[WARN] Could not retrieve feature names:", e)

    # Compute permutation importances for numeric features of the composition model.
    # We evaluate importances on the training split to avoid leaking test data.  If
    # permutation importance fails (e.g. due to version compatibility), we
    # silently ignore and proceed without the importances.
    importances_dict = {}
    try:
        from sklearn.inspection import permutation_importance

        perm = permutation_importance(
            comp_pipeline, X_train, y_comp_train, n_repeats=5, random_state=42, n_jobs=1
        )
        importances = perm.importances_mean
        num_count = len(numeric_cols)
        numeric_importances = importances[:num_count]
        importances_dict = {
            col: float(val) for col, val in zip(numeric_cols, numeric_importances)
        }
    except Exception:
        # If permutation importance isn't available, skip storing importances
        importances_dict = {}

    # Save both pipelines in a dictionary
    model_dict = {
        "composition": comp_pipeline,
        "condition": cond_pipeline,
        "numeric_cols": numeric_cols,
        "numeric_importances": importances_dict,
    }
    with open(output_path, "wb") as f:
        pickle.dump(model_dict, f)
    print(f"Trained models saved to {output_path}.")
    return model_dict


if __name__ == "__main__":
    train_and_save_models()

    