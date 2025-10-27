"""
This module trains a machine‑learning model on a dataset of high entropy alloy
stress‑strain curves to infer alloy compositions and processing conditions from
an input stress–strain curve.  The provided dataset lives as a single JSON
file in the same directory as this script and contains engineering/true stress
versus strain curves alongside rich textual metadata and pre‑computed
Kocks–Mecking hardening parameters.  During training we perform a number of
feature engineering steps:

* Numeric features extracted from each curve include extrema (max/min/mean
  stress and strain), the area under the curve, the initial work‑hardening
  slope, statistics about the stress and strain distributions and the
  Kocks–Mecking parameters.
* Textual features are formed by concatenating the descriptive fields
  associated with each curve (description, about_curve, differences and
  commonalities) as well as the enclosing paper and graph titles.  These
  strings are vectorised with a TF–IDF encoder to provide a low‑dimensional
  representation.

We train two gradient boosted tree classifiers: one to predict the base alloy
composition (i.e. the relative elemental percentages) and another to predict
the experimental condition string (e.g. strain rate or test temperature).  A
third model is trained on the combined label (composition plus condition) and
its accuracy is reported for completeness.  A simple utility is provided to
compute the Kocks–Mecking hardening parameters from a true stress–true strain
Excel file should you wish to apply the trained model to new data.  This
function uses a Savitzky–Golay filter to smooth the curve, estimates the
work‑hardening rate and fits a linear Kocks–Mecking model to extract
θ₀ and σₛ.

Running this script as the main module will load the JSON file, perform a
train/test split (80/20), train the models and report the accuracies on the
held‑out set.  The trained models and the preprocessing pipeline are saved
into a pickle file for later use.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier


def find_json_file(pattern: str = "*.json") -> str:
    """Locate the single JSON file in the current directory.

    Assumes exactly one JSON file exists in the directory and raises a
    RuntimeError otherwise.
    """
    import glob

    files = glob.glob(pattern)
    # Filter out JSON files that are likely not the dataset (e.g. package.json)
    json_files = [f for f in files if f.lower().endswith(".json")]
    if not json_files:
        raise RuntimeError("No JSON files found in the current directory.")
    # Prefer files containing 'papers' or 'combined' in their name.  If none
    # match, fall back to the largest JSON file.
    preferred = [f for f in json_files if ("paper" in f.lower() or "combined" in f.lower())]
    if preferred:
        # If multiple preferred files exist, choose the largest by size
        preferred.sort(key=lambda fname: os.path.getsize(fname), reverse=True)
        return preferred[0]
    # Choose the largest JSON file when no preferred names are found
    json_files.sort(key=lambda fname: os.path.getsize(fname), reverse=True)
    return json_files[0]


def comp_dict_to_str(comp: Dict[str, float]) -> str:
    """Convert a composition dictionary into a canonical string.

    Elements are sorted alphabetically and concatenated as "ElementPercent".
    For example, {"Fe":49, "Mn":30, "Co":10, "Cr":10, "N":1} becomes
    "Co10-Cr10-Fe49-Mn30-N1".
    """
    return "-".join([f"{elem}{comp[elem]}" for elem in sorted(comp)])


def extract_numeric_features(curve: Dict) -> Dict[str, float]:
    """Compute a suite of numeric features from a curve entry.

    The stress–strain data are summarised by various statistics.  Where
    Kocks–Mecking parameters are available they are directly included,
    otherwise NaNs are filled in for those fields.  Stacking fault energy
    (if present) is also appended.
    """
    data_points: List[Dict[str, float]] = curve.get("curve_raw_data", {}).get("data", [])
    xs = np.array([pt["x"] for pt in data_points], dtype=float)
    ys = np.array([pt["y"] for pt in data_points], dtype=float)

    # Sanity check in case of missing data
    if xs.size == 0 or ys.size == 0:
        xs = np.array([0.0])
        ys = np.array([0.0])

    features: Dict[str, float] = {}
    features["max_stress"] = float(np.max(ys))
    features["min_stress"] = float(np.min(ys))
    features["mean_stress"] = float(np.mean(ys))
    features["median_stress"] = float(np.median(ys))
    features["std_stress"] = float(np.std(ys))
    features["max_strain"] = float(np.max(xs))
    features["min_strain"] = float(np.min(xs))
    features["mean_strain"] = float(np.mean(xs))
    features["median_strain"] = float(np.median(xs))
    features["std_strain"] = float(np.std(xs))
    # range of strain (peak to peak).  Avoid using ndarray.ptp method (removed in
    # NumPy 2.0) and instead call the top‑level np.ptp function.
    features["range_strain"] = float(np.ptp(xs))
    features["num_points"] = float(len(xs))
    # Numerical integration: area under the stress–strain curve
    # Sort by strain to ensure correct trapezoidal integration
    sorted_idx = np.argsort(xs)
    xs_sorted = xs[sorted_idx]
    ys_sorted = ys[sorted_idx]
    try:
        area = float(np.trapz(ys_sorted, xs_sorted))
    except Exception:
        area = 0.0
    features["area"] = area
    # Initial slope determined from the first three points; fall back to slope of
    # all points if fewer than three are available.
    x_init = xs_sorted[:3] if xs_sorted.size >= 3 else xs_sorted
    y_init = ys_sorted[:3] if ys_sorted.size >= 3 else ys_sorted
    # Compute initial slope if there is variation in the x values
    if np.ptp(x_init) > 0:
        slope = np.polyfit(x_init, y_init, 1)[0]
    else:
        slope = 0.0
    features["initial_slope"] = float(slope)

    # Kocks–Mecking parameters (two different spellings exist in the dataset)
    km = curve.get("Kocks–Mecking_hardening_parameters") or curve.get(
        "Kocks-Mecking_hardening_parameters"
    )
    km_defaults = dict(
        theta0_MPa=np.nan,
        sigma_sat_MPa=np.nan,
        goodness_of_fit_R2=np.nan,
    )
    # Fit strain range is a two element list
    if km:
        features["theta0_MPa"] = float(km.get("theta0_MPa", np.nan))
        features["sigma_sat_MPa"] = float(km.get("sigma_sat_MPa", np.nan))
        fit_range = km.get("fit_strain_range", [np.nan, np.nan])
        features["fit_range_start"] = float(fit_range[0]) if len(fit_range) > 0 else np.nan
        features["fit_range_end"] = float(fit_range[1]) if len(fit_range) > 1 else np.nan
        savgol = km.get("savgol_filter", {})
        features["savgol_window"] = float(savgol.get("window_points", np.nan))
        features["savgol_order"] = float(savgol.get("poly_order", np.nan))
        features["goodness_R2"] = float(km.get("goodness_of_fit_R2", np.nan))
        # Character length of the comment as a rudimentary text measure
        features["km_comment_len"] = float(len(km.get("comment", "")))
    else:
        features["theta0_MPa"] = np.nan
        features["sigma_sat_MPa"] = np.nan
        features["fit_range_start"] = np.nan
        features["fit_range_end"] = np.nan
        features["savgol_window"] = np.nan
        features["savgol_order"] = np.nan
        features["goodness_R2"] = np.nan
        features["km_comment_len"] = 0.0

    # stacking fault energy, if available
    sfe = curve.get("stacking_fault_energy_calculated_From_the_alloy_composition_directly")
    features["stacking_fault_energy"] = float(sfe) if sfe is not None else np.nan

    return features


def extract_text(curve: Dict, graph: Dict, paper: Dict) -> str:
    """Concatenate relevant textual fields into one document for TF–IDF.

    Missing keys are silently ignored.  The resulting string is lowercased.
    """
    text_fields = []
    # Curve level descriptions
    for key in (
        "curve_description",
        "about_curve",
        "what_is_different_between_this_curve_and_other_curves_in_the_same_graph",
        "what_is_common_between_this_curve_and_other_curves_in_the_same_graph",
    ):
        val = curve.get(key)
        if isinstance(val, str):
            text_fields.append(val)
    # Graph title and description
    for key in ("title", "description", "about_graph"):
        val = graph.get(key)
        if isinstance(val, str):
            text_fields.append(val)
    # Paper title
    ptitle = paper.get("paper_title")
    if isinstance(ptitle, str):
        text_fields.append(ptitle)
    return " \n ".join(text_fields).lower()


def parse_condition_label(label: str) -> str:
    """Parse a raw condition label into a standardised categorical token.

    Labels provided in the dataset encode a variety of experimental
    parameters such as strain rate, temperature or heat treatment.  This
    function attempts to extract and normalise those parameters so that
    similar conditions map to the same token.  The patterns recognised
    include:

    * "77 K", "293 K", etc. → ``temp_77K``, ``temp_293K``
    * "800 °C", "400°C", etc. → ``temp_800C``, etc.
    * "0.01 s⁻¹", "10⁻³ s⁻¹", etc. → ``strainrate_0.01s^-1``, etc.
    * "900 °C-5 min" → ``temp_900C``, ``heat_5min``
    * "CR70 %" → ``coldroll_70%``

    Labels not matching any pattern are returned lowercased.
    """
    import re

    lbl = label.strip().lower()
    # Extract Kelvin temperatures (e.g. 77 K, 298 K)
    m = re.search(r"(\d+(?:\.\d+)?)\s*k", lbl)
    if m:
        return f"temp_{m.group(1)}K"
    # Extract Celsius temperatures (e.g. 800 °c, 900c)
    m = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*c", lbl)
    if m:
        return f"temp_{m.group(1)}C"
    # Extract exponential or decimal strain rates (e.g. 0.01 s⁻¹, 10⁻³ s⁻¹, 1 s^-1)
    # Pattern for decimals like "0.01 s⁻¹" or "1 s⁻¹"
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*s\s*[\^]?[\-⁻]1", lbl)
    if m:
        return f"strainrate_{m.group(1)}s^-1"
    # Pattern for scientific notation using superscript minus (e.g. "10⁻³")
    m = re.search(r"10\s*([⁻–−-])\s*([0-9]+)\s*s", lbl)
    if m:
        exponent = m.group(2)
        return f"strainrate_1e-{exponent}s^-1"
    # Pattern for heat treatment time
    m = re.search(r"(\d+)\s*min", lbl)
    if m:
        return f"heat_{m.group(1)}min"
    # Pattern for cold rolling percentage
    m = re.search(r"cr\s*(\d+)\s*%", lbl)
    if m:
        return f"coldroll_{m.group(1)}%"
    # Default: return the label unchanged
    return lbl


def categorize_condition(label: str) -> str:
    """Collapse the parsed condition into a broad category.

    Categories are defined as follows:

    * cryogenic_temp  – temperatures below 200 K.
    * room_temp      – temperatures between 200 K and 400 K.
    * high_temp      – temperatures greater than 400 K or Celsius values above 200 °C.
    * low_rate       – strain rates below 0.1 s⁻¹.
    * medium_rate    – strain rates between 0.1 s⁻¹ and 1 s⁻¹ (inclusive).
    * high_rate      – strain rates above 1 s⁻¹.
    * heat_treatment – labels mentioning minutes (min) suggest heat treatment.
    * cold_rolling   – labels mentioning CR percentages.
    * other          – any label that does not fit into the above.
    """
    import re
    lbl = label.lower()
    # cryogenic or room temperature (K)
    m = re.search(r"(\d+(?:\.\d+)?)\s*k", lbl)
    if m:
        val = float(m.group(1))
        if val < 200:
            return "cryogenic_temp"
        elif val <= 400:
            return "room_temp"
        else:
            return "high_temp"
    # Celsius temperature
    m = re.search(r"(\d+(?:\.\d+)?)\s*°?\s*c", lbl)
    if m:
        val = float(m.group(1))
        if val <= 200:
            return "room_temp"
        else:
            return "high_temp"
    # strain rates
    # decimals like "0.01 s⁻¹" or scientific notation using superscript minus
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*s\s*[\^]?[\-⁻]1", lbl)
    if m:
        rate = float(m.group(1))
        if rate < 0.1:
            return "low_rate"
        elif rate <= 1.0:
            return "medium_rate"
        else:
            return "high_rate"
    m = re.search(r"10\s*[⁻–−-]\s*([0-9]+)\s*s", lbl)
    if m:
        exponent = int(m.group(1))
        # 10^-3 -> 1e-3
        rate = 10 ** (-exponent)
        if rate < 0.1:
            return "low_rate"
        elif rate <= 1.0:
            return "medium_rate"
        else:
            return "high_rate"
    # heat treatment
    if "min" in lbl:
        return "heat_treatment"
    # cold rolling reduction
    if "cr" in lbl and "%" in lbl:
        return "cold_rolling"
    return "other"


def load_dataset(json_path: str) -> pd.DataFrame:
    """Load the JSON dataset and return a DataFrame of engineered features and labels.

    Each row corresponds to one curve in the input JSON.  The DataFrame
    contains numeric features, the concatenated text, the composition label,
    the condition label and the combined composition+condition label.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for paper in data.get("papers", []):
        for graph in paper.get("graphs", []):
            for curve in graph.get("curves", []):
                numeric_features = extract_numeric_features(curve)
                text_content = extract_text(curve, graph, paper)
                comp_label = comp_dict_to_str(
                    curve.get("alloy_composition_in_percentages_corresponding_to_this_curve", {})
                )
                condition_label = curve.get("curve_label", "")
                combined_label = f"{comp_label}|{condition_label}"
                # Parse and normalise the condition label
                parsed_condition = parse_condition_label(condition_label)
                category = categorize_condition(condition_label)
                row = dict(numeric_features)
                row.update(
                    dict(
                        text=text_content,
                        comp_label=comp_label,
                        condition_label=condition_label,
                        parsed_condition_label=parsed_condition,
                        condition_category=category,
                        combined_label=combined_label,
                    )
                )
                rows.append(row)
    df = pd.DataFrame(rows)
    return df


def build_preprocessor(text_col: str, numeric_cols: List[str]) -> ColumnTransformer:
    """Construct a ColumnTransformer that processes numeric and text features.

    * Numeric columns are scaled with a StandardScaler (to zero mean/unit variance).
    * The text column is vectorised with TF–IDF using a modest vocabulary size.
    """
    text_vectorizer = TfidfVectorizer(
        max_features=300,
        ngram_range=(1, 2),
        stop_words="english",
        strip_accents="unicode",
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("text", text_vectorizer, text_col),
        ],
        remainder="drop",
    )
    return preprocessor


# Helper function for converting sparse matrices to dense; defined at module scope
# so that it can be pickled when used inside a FunctionTransformer.  A lambda
# defined inside a function cannot be pickled by default.
def _to_dense_matrix(x):
    """Convert a scipy sparse matrix to a dense numpy array when necessary."""
    if hasattr(x, "toarray"):
        return x.toarray()
    return x


def train_models(df: pd.DataFrame) -> Tuple[Pipeline, Pipeline, Pipeline, Dict[str, float]]:
    """Train gradient boosted tree models for composition, condition and combined labels.

    Returns three fitted pipelines along with a dictionary of accuracies on the
    held‑out test set.  Each pipeline includes the preprocessing stage and the
    classifier itself.
    """
    # Identify feature columns
    # Select numeric feature columns.  Exclude any text or label columns.
    excluded = {
        "text",
        "comp_label",
        "condition_label",
        "parsed_condition_label",
        "condition_category",
        "combined_label",
    }
    feature_cols = [col for col in df.columns if col not in excluded]
    numeric_cols = feature_cols

    # Preprocessor shared by all models
    preprocessor = build_preprocessor(text_col="text", numeric_cols=numeric_cols)

    # Train/test split on the full data for each label; we use the same indices for
    # all tasks to facilitate consistent comparison.  Because there are relatively
    # few samples per class we do not stratify on the label to avoid failures.
    X = df[["text"] + numeric_cols]
    y_comp = df["comp_label"]
    # Use the coarse condition category for the condition classifier
    y_cond = df["condition_category"]
    # Combine composition and condition category into a single label
    y_comb = df["comp_label"] + "|" + df["condition_category"]

    X_train, X_test, y_comp_train, y_comp_test, y_cond_train, y_cond_test, y_comb_train, y_comb_test = train_test_split(
        X,
        y_comp,
        y_cond,
        y_comb,
        test_size=0.2,
        random_state=42,
    )

    # Composition classifier
    from sklearn.preprocessing import FunctionTransformer

    # HistGradientBoosting does not accept sparse input.  Use a FunctionTransformer
    # to convert the feature matrix to dense after preprocessing.  The helper
    # function `_to_dense_matrix` is defined at the module scope and thus
    # picklable.
    clf_comp = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.1,
        max_iter=500,
        random_state=42,
    )
    pipe_comp = Pipeline([
        ("preprocessor", preprocessor),
        ("to_dense", FunctionTransformer(_to_dense_matrix)),
        ("classifier", clf_comp),
    ])
    pipe_comp.fit(X_train, y_comp_train)
    y_comp_pred = pipe_comp.predict(X_test)
    comp_accuracy = float(accuracy_score(y_comp_test, y_comp_pred))

    # Condition classifier
    # The number of unique condition labels is larger but still manageable.
    clf_cond = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.1,
        max_iter=500,
        random_state=123,
    )
    pipe_cond = Pipeline([
        ("preprocessor", preprocessor),
        ("to_dense", FunctionTransformer(_to_dense_matrix)),
        ("classifier", clf_cond),
    ])
    pipe_cond.fit(X_train, y_cond_train)
    y_cond_pred = pipe_cond.predict(X_test)
    cond_accuracy = float(accuracy_score(y_cond_test, y_cond_pred))

    # Combined classifier
    clf_comb = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.1,
        max_iter=600,
        random_state=99,
    )
    pipe_comb = Pipeline([
        ("preprocessor", preprocessor),
        ("to_dense", FunctionTransformer(_to_dense_matrix)),
        ("classifier", clf_comb),
    ])
    pipe_comb.fit(X_train, y_comb_train)
    y_comb_pred = pipe_comb.predict(X_test)
    comb_accuracy = float(accuracy_score(y_comb_test, y_comb_pred))

    accuracies = {
        "composition_accuracy": comp_accuracy,
        "condition_accuracy": cond_accuracy,
        "combined_accuracy": comb_accuracy,
    }

    return pipe_comp, pipe_cond, pipe_comb, accuracies


def save_models(pipe_comp: Pipeline, pipe_cond: Pipeline, pipe_comb: Pipeline, filename: str = "trained_models.pkl") -> None:
    """Persist the fitted pipelines to disk via pickle."""
    with open(filename, "wb") as f:
        pickle.dump({"composition": pipe_comp, "condition": pipe_cond, "combined": pipe_comb}, f)


def load_models(filename: str = "trained_models.pkl") -> Dict[str, Pipeline]:
    """Load previously saved models from disk."""
    with open(filename, "rb") as f:
        models = pickle.load(f)
    return models


def compute_kocks_mecking_parameters_from_excel(excel_path: str) -> Dict[str, object]:
    """Estimate Kocks–Mecking hardening parameters from a true stress–true strain Excel file.

    The Excel file is expected to have at least two columns; the first found
    numerical column will be treated as strain and the second as stress.  The
    stress data are smoothed with a Savitzky–Golay filter, the work‑hardening
    rate is estimated by differentiating the smoothed curve and the stage III
    region is heuristically selected as the last 30 % of the data.  A linear
    regression of θ vs σ in this region yields the initial hardening rate
    (θ₀) and the saturation stress (σₛ).  The returned dictionary mirrors
    the structure of entries found in the original JSON dataset.

    Parameters
    ----------
    excel_path : str
        Path to the Excel file containing true strain and true stress columns.

    Returns
    -------
    dict
        A dictionary with keys "theta0_MPa", "sigma_sat_MPa", "fit_strain_range",
        "savgol_filter", "goodness_of_fit_R2" and "comment".
    """
    # Load Excel; assume the first sheet holds the data
    df = pd.read_excel(excel_path, engine="openpyxl")
    # Identify numeric columns; assume two numeric columns correspond to strain and stress
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        raise ValueError("Excel file must contain at least two numeric columns for strain and stress.")
    # Use the first numeric column as strain and second as stress
    strain = df[numeric_cols[0]].to_numpy(dtype=float)
    stress = df[numeric_cols[1]].to_numpy(dtype=float)
    # Remove NaNs
    mask = ~np.isnan(strain) & ~np.isnan(stress)
    strain = strain[mask]
    stress = stress[mask]
    # Sort by strain to ensure monotonic increasing order
    sort_idx = np.argsort(strain)
    strain = strain[sort_idx]
    stress = stress[sort_idx]
    # Smooth stress with Savitzky–Golay filter
    window_points = 7 if len(stress) >= 7 else (len(stress) // 2 * 2 + 1)
    poly_order = 3 if window_points > 3 else 1
    stress_smooth = savgol_filter(stress, window_length=window_points, polyorder=poly_order)
    # Compute work‑hardening rate θ = dσ/dε (MPa)
    d_sigma_d_epsilon = np.gradient(stress_smooth, strain)
    # Choose stage‑III region: last 30 % of strain values
    start_index = int(len(strain) * 0.7)
    stage_strain = strain[start_index:]
    stage_stress = stress_smooth[start_index:]
    stage_theta = d_sigma_d_epsilon[start_index:]
    # Linear regression: θ = m * σ + c; derive m and c
    if len(stage_stress) < 2:
        # Not enough points; return NaNs
        return {
            "theta0_MPa": np.nan,
            "sigma_sat_MPa": np.nan,
            "fit_strain_range": [float(strain[0]), float(strain[-1])],
            "savgol_filter": {"window_points": window_points, "poly_order": poly_order},
            "goodness_of_fit_R2": np.nan,
            "comment": "Insufficient data for regression.",
        }
    # Fit linear regression to θ vs σ
    A = np.vstack([stage_stress, np.ones_like(stage_stress)]).T
    m, c = np.linalg.lstsq(A, stage_theta, rcond=None)[0]
    # Compute sigma_sat and theta0 from slope and intercept
    theta0 = c
    # Avoid division by zero
    sigma_sat = (theta0 / -m) if m != 0 else np.nan
    # Goodness of fit (coefficient of determination R²)
    theta_pred = m * stage_stress + c
    ss_res = float(np.sum((stage_theta - theta_pred) ** 2))
    ss_tot = float(np.sum((stage_theta - np.mean(stage_theta)) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    return {
        "theta0_MPa": float(theta0),
        "sigma_sat_MPa": float(sigma_sat),
        "fit_strain_range": [float(stage_strain[0]), float(stage_strain[-1])],
        "savgol_filter": {"window_points": int(window_points), "poly_order": int(poly_order)},
        "goodness_of_fit_R2": float(r_squared),
        "comment": "Estimated parameters using stage‑III linear fit.",
    }


def main() -> None:
    # Locate and load the dataset
    json_path = find_json_file()
    print(f"Loading dataset from {json_path}...")
    df = load_dataset(json_path)
    print(f"Loaded {len(df)} curves. Preparing to train models...")
    # Train models
    pipe_comp, pipe_cond, pipe_comb, accuracies = train_models(df)
    # Save models for future use
    model_file = "trained_models.pkl"
    save_models(pipe_comp, pipe_cond, pipe_comb, filename=model_file)
    print(f"Models saved to {model_file}.")
    # Report accuracies
    print("Accuracy on held‑out test set:")
    for k, v in accuracies.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()