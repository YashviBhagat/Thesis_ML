"""
predict_gui.py
==============

This module provides a graphical interface for predicting alloy composition and
experimental conditions from stress–strain data.  The user can drag and drop
CSV files or browse for them.  Two input modes are supported: true stress–true
strain and engineering stress–strain (which is internally converted to true
values).  The script loads a pre‑trained model from ``model.pkl`` and uses
feature engineering routines consistent with the training pipeline.  A second
tab presents a simple visualisation of feature importances to give the user
insight into how the model arrived at its prediction.

Due to environment constraints this script cannot be executed in the current
headless notebook, but it is written to be runnable on a local Windows
machine with a standard Python installation (including ``tkinter`` and
``matplotlib``).  If drag‑and‑drop support is available via ``tkinter.dnd``
on your system it will be used; otherwise clicking the drop area will open a
file dialog.

Usage:

    python predict_gui.py

Ensure that ``model.pkl`` produced by ``generate_model.py`` resides in the
same directory.  Required third‑party packages: ``numpy``, ``pandas``,
``matplotlib`` and ``scikit‑learn``.
"""

import os
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import pickle

import matplotlib
# Use TkAgg backend for embedding plots in tkinter
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Type hint for Pipeline
from sklearn.pipeline import Pipeline

# Import helper functions from training script for feature extraction
from model_training_and_prediction import (
    extract_numeric_features,
    compute_kocks_mecking_parameters_from_excel,
    _to_dense_matrix,
)


def load_model(model_path: str = "model.pkl") -> Dict[str, Any]:
    """Load the trained model dictionary from disk."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def convert_engineering_to_true(strain: np.ndarray, stress: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert engineering stress–strain data to true stress–strain.

    Parameters
    ----------
    strain : np.ndarray
        Engineering strain (dimensionless).
    stress : np.ndarray
        Engineering stress (same units as desired output).

    Returns
    -------
    (true_strain, true_stress) : Tuple[np.ndarray, np.ndarray]
        Arrays of true strain and true stress.
    """
    true_strain = np.log1p(strain)
    true_stress = stress * (1 + strain)
    return true_strain, true_stress


def read_csv_data(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read a two‑column CSV file containing strain and stress values.

    The first column is assumed to be strain and the second stress.  The
    delimiter may be comma or tab.  Non‑numeric rows are skipped.

    Parameters
    ----------
    file_path : str
        Path to the CSV file.

    Returns
    -------
    (strain, stress) : Tuple[np.ndarray, np.ndarray]
        Numpy arrays of strain and stress.
    """
    try:
        # Try comma delimiter first
        df = pd.read_csv(file_path, header=None)
        if df.shape[1] < 2:
            # Fallback to tab delimiter
            df = pd.read_csv(file_path, header=None, delimiter="\t")
    except Exception:
        # Fallback to whitespace delimited
        df = pd.read_csv(file_path, header=None, delim_whitespace=True)
    # Coerce to numeric and drop rows with missing values
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    strain = df.iloc[:, 0].to_numpy(dtype=float)
    stress = df.iloc[:, 1].to_numpy(dtype=float)
    return strain, stress


def compute_numeric_features_from_arrays(strain: np.ndarray, stress: np.ndarray) -> Dict[str, float]:
    """Wrap the extract_numeric_features function to accept arrays directly."""
    # Create a dummy curve dict to reuse the existing feature extraction
    curve_dict = {
        "curve_raw_data": {
            "data": [{"x": float(x), "y": float(y)} for x, y in zip(strain, stress)]
        },
        # Provide an empty Kocks–Mecking parameter placeholder so that
        # extract_numeric_features doesn't attempt to look for it.
    }
    return extract_numeric_features(curve_dict)


def compute_kocks_mecking_from_arrays(strain: np.ndarray, stress: np.ndarray) -> Dict[str, Any]:
    """Compute Kocks–Mecking parameters from strain and stress arrays.

    This uses the same approach as the Excel function but accepts arrays
    directly.  The Savitzky–Golay window size and polynomial order are
    selected heuristically based on the length of the input.
    """
    if len(strain) < 5:
        return {
            "theta0_MPa": np.nan,
            "sigma_sat_MPa": np.nan,
            "fit_strain_range": [float(strain[0]) if len(strain) else np.nan, float(strain[-1]) if len(strain) else np.nan],
            "savgol_filter": {"window_points": len(strain), "poly_order": 1},
            "goodness_of_fit_R2": np.nan,
            "comment": "Insufficient data for regression.",
        }
    # Determine window size: nearest odd integer less than one third of points
    size = len(stress)
    window = size // 3
    if window % 2 == 0:
        window += 1
    if window < 5:
        window = 5
    from scipy.signal import savgol_filter

    # Smooth stress
    stress_smooth = savgol_filter(stress, window_length=window, polyorder=3)
    # Work‑hardening rate
    theta = np.gradient(stress_smooth, strain)
    # Use the last 30 % of the data for fitting
    start = int(0.7 * len(strain))
    sigma_stage = stress_smooth[start:]
    theta_stage = theta[start:]
    strain_stage = strain[start:]
    # Linear regression
    A = np.vstack([sigma_stage, np.ones_like(sigma_stage)]).T
    m, c = np.linalg.lstsq(A, theta_stage, rcond=None)[0]
    theta0 = c
    sigma_sat = (theta0 / -m) if m != 0 else np.nan
    theta_pred = m * sigma_stage + c
    ss_res = np.sum((theta_stage - theta_pred) ** 2)
    ss_tot = np.sum((theta_stage - np.mean(theta_stage)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    return {
        "theta0_MPa": float(theta0),
        "sigma_sat_MPa": float(sigma_sat),
        "fit_strain_range": [float(strain_stage[0]), float(strain_stage[-1])],
        "savgol_filter": {"window_points": int(window), "poly_order": 3},
        "goodness_of_fit_R2": float(r2),
        "comment": "Estimated parameters using stage‑III linear fit.",
    }


def create_explanation_figure(importances_dict: Dict[str, float]) -> plt.Figure:
    """Create a bar chart of numeric feature importances stored in the model.

    If no importances are available (e.g. older model file), an empty chart
    with a message is returned.
    """
    fig = plt.Figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    if importances_dict:
        # Sort features by importance and take the top ten
        sorted_feats = sorted(importances_dict.items(), key=lambda kv: kv[1], reverse=True)
        top_feats = sorted_feats[:10]
        labels = [f[0] for f in top_feats][::-1]
        values = [f[1] for f in top_feats][::-1]
        ax.barh(range(len(labels)), values, align="center")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Importance (relative units)")
        ax.set_title("Top 10 numeric feature importances")
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, "Feature importances unavailable", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


class StressStrainPredictorApp(tk.Tk):
    def __init__(self, model_path: str = "model.pkl"):
        super().__init__()
        self.title("Alloy Predictor – Stress–Strain")
        self.geometry("900x600")
        self.model_dict = load_model(model_path)
        self.composition_model = self.model_dict["composition"]
        self.condition_model = self.model_dict["condition"]
        self.numeric_cols = self.model_dict["numeric_cols"]

        # Disable drag‑and‑drop support by default.  On many Windows systems
        # the TkDnD extension is not available, which leads to AttributeError
        # when registering drop targets.  Setting this flag to False avoids
        # attempting to register unsupported methods.  Users can still click
        # the drop area to browse for files.
        self.dnd_supported = False

        self._build_ui()

    def _build_ui(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        # Tab for true stress–strain input
        self.true_tab = ttk.Frame(notebook)
        notebook.add(self.true_tab, text="True Stress–Strain Input")
        self._build_input_tab(self.true_tab, is_engineering=False)

        # Tab for engineering stress–strain input
        self.eng_tab = ttk.Frame(notebook)
        notebook.add(self.eng_tab, text="Engineering Stress–Strain Input")
        self._build_input_tab(self.eng_tab, is_engineering=True)

        # Explanation tab
        self.explain_tab = ttk.Frame(notebook)
        notebook.add(self.explain_tab, text="Model Explanation")
        self._build_explanation_tab(self.explain_tab)

    def _build_input_tab(self, parent: ttk.Frame, is_engineering: bool):
        # Instruction label
        instr = (
            "Drag and drop a CSV file containing two columns (strain and stress)\n"
            "or click the area below to browse."
        )
        tk.Label(parent, text=instr, wraplength=600, justify="left").pack(pady=10)

        drop_frame = tk.Frame(parent, relief="ridge", bd=2, height=100)
        drop_frame.pack(fill="x", padx=20, pady=10)
        drop_label = tk.Label(drop_frame, text="Drop file here or click to browse", fg="gray")
        drop_label.place(relx=0.5, rely=0.5, anchor="center")

        # Progress bar
        progress = ttk.Progressbar(parent, mode="determinate")
        progress.pack(fill="x", padx=20, pady=5)

        # Results text
        result_text = tk.Text(parent, height=12, wrap="word")
        result_text.pack(fill="both", expand=True, padx=20, pady=10)

        # Bind click to open file dialog
        def on_click(event):
            self._browse_file(is_engineering, progress, result_text)

        drop_frame.bind("<Button-1>", on_click)
        drop_label.bind("<Button-1>", on_click)

        # Drag and drop support if available and supported by the widget
        if self.dnd_supported:
            try:
                import tkinter.dnd as dnd  # type: ignore

                def handle_drop(event):
                    files = self.tk.splitlist(event.data)
                    if files:
                        file_path = files[0]
                        self._process_file(file_path, is_engineering, progress, result_text)

                drop_frame.drop_target_register(dnd.DND_FILES)
                drop_frame.dnd_bind("<<Drop>>", handle_drop)
                drop_label.drop_target_register(dnd.DND_FILES)
                drop_label.dnd_bind("<<Drop>>", handle_drop)
            except Exception:
                # If drop registration fails, silently ignore and rely on click to browse
                pass

        # Store references on the frame for later use if needed
        parent.drop_frame = drop_frame
        parent.progress = progress
        parent.result_text = result_text

    def _build_explanation_tab(self, parent: ttk.Frame):
        instr = (
            "This tab illustrates how the model weighs different numeric features.\n"
            "The bar chart shows the top 10 numeric feature importances used to\n"
            "train the composition classifier.  Higher bars indicate greater influence\n"
            "on the model's decision."
        )
        tk.Label(parent, text=instr, wraplength=600, justify="left").pack(pady=10)
        # Create and embed the figure
        # Pull numeric importances from the loaded model, if present
        importances_dict = self.model_dict.get("numeric_importances", {})
        fig = create_explanation_figure(importances_dict)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)

    def _browse_file(self, is_engineering: bool, progress: ttk.Progressbar, result_text: tk.Text):
        filetypes = [("CSV files", "*.csv"), ("All files", "*.*")]
        filename = filedialog.askopenfilename(title="Select CSV file", filetypes=filetypes)
        if filename:
            self._process_file(filename, is_engineering, progress, result_text)

    def _process_file(self, filepath: str, is_engineering: bool, progress: ttk.Progressbar, result_text: tk.Text):
        # Clear previous result
        result_text.delete("1.0", tk.END)
        # Start a background thread to avoid blocking the UI
        thread = threading.Thread(
            target=self._run_prediction,
            args=(filepath, is_engineering, progress, result_text),
        )
        thread.start()

    def _run_prediction(self, filepath: str, is_engineering: bool, progress: ttk.Progressbar, result_text: tk.Text):
        # Simulate progress bar animation
        def animate_bar(target_value: int, delay: float):
            current = progress["value"]
            step = (target_value - current) / 20
            for _ in range(20):
                current += step
                progress["value"] = current
                time.sleep(delay)
            progress["value"] = target_value

        try:
            progress["value"] = 0
            animate_bar(20, 0.02)
            strain, stress = read_csv_data(filepath)
            # Convert engineering to true values if required
            if is_engineering:
                animate_bar(40, 0.02)
                strain, stress = convert_engineering_to_true(strain, stress)
            # Compute numeric features
            animate_bar(60, 0.02)
            num_feats = compute_numeric_features_from_arrays(strain, stress)
            # Compute Kocks–Mecking parameters and integrate into features
            kmp = compute_kocks_mecking_from_arrays(strain, stress)
            # Flatten K–M parameters into numeric features
            num_feats.update({
                "theta0_MPa": kmp.get("theta0_MPa", np.nan),
                "sigma_sat_MPa": kmp.get("sigma_sat_MPa", np.nan),
                "fit_range_start": kmp.get("fit_strain_range", [np.nan, np.nan])[0],
                "fit_range_end": kmp.get("fit_strain_range", [np.nan, np.nan])[1],
                "savgol_window": kmp.get("savgol_filter", {}).get("window_points", np.nan),
                "savgol_order": kmp.get("savgol_filter", {}).get("poly_order", np.nan),
                "goodness_R2": kmp.get("goodness_of_fit_R2", np.nan),
                "km_comment_len": float(len(kmp.get("comment", ""))),
            })
            animate_bar(80, 0.02)
            # Build a single‑row DataFrame with the required numeric columns
            row = {col: num_feats.get(col, np.nan) for col in self.numeric_cols}
            df = pd.DataFrame([row])
            df.insert(0, "text", "")
            # Predict composition and condition
            comp_pred = self.composition_model.predict(df[["text"] + self.numeric_cols])[0]
            cond_pred = self.condition_model.predict(df[["text"] + self.numeric_cols])[0]
            animate_bar(100, 0.02)
            # Display results
            # Parse composition string into dict for readability
            def parse_comp(s: str) -> Dict[str, float]:
                parts = s.split("-")
                return {p.rstrip("0123456789"): float(p[len(p.rstrip("0123456789")):]) for p in parts}

            comp_dict = parse_comp(comp_pred)
            # Human‑friendly condition description
            cond_desc = {
                "cryogenic_temp": "Cryogenic temperature (<200 K)",
                "room_temp": "Room temperature (200–400 K or ≤200 °C)",
                "high_temp": "High temperature (>400 K or >200 °C)",
                "low_rate": "Low strain rate (<0.1 s⁻¹)",
                "medium_rate": "Medium strain rate (0.1–1 s⁻¹)",
                "high_rate": "High strain rate (>1 s⁻¹)",
                "heat_treatment": "Heat treatment (minutes)",
                "cold_rolling": "Cold rolling percentage",
                "other": "Other condition",
            }.get(cond_pred, cond_pred)
            # Compose result text
            result_lines = []
            result_lines.append(f"Predicted alloy composition: {comp_pred}")
            result_lines.append("Elemental breakdown:")
            for elem, pct in comp_dict.items():
                result_lines.append(f"  {elem}: {pct}%")
            result_lines.append("")
            result_lines.append(f"Predicted condition category: {cond_pred}")
            result_lines.append(f"Description: {cond_desc}")
            result_lines.append("")
            result_lines.append("Kocks–Mecking parameters computed from the input:")
            result_lines.append(f"  θ₀ (MPa): {kmp.get('theta0_MPa'):.3f}")
            result_lines.append(f"  σₛ (MPa): {kmp.get('sigma_sat_MPa'):.3f}")
            result_lines.append(f"  Fit strain range: {kmp.get('fit_strain_range')}")
            result_lines.append(f"  R²: {kmp.get('goodness_of_fit_R2'):.3f}")
            # Update text widget
            result_text.configure(state="normal")
            result_text.delete("1.0", tk.END)
            result_text.insert(tk.END, "\n".join(result_lines))
            result_text.configure(state="disabled")
        except Exception as e:
            # Reset progress bar
            progress["value"] = 0
            result_text.configure(state="normal")
            result_text.delete("1.0", tk.END)
            result_text.insert(tk.END, f"Error processing file: {e}")
            result_text.configure(state="disabled")
            messagebox.showerror("Error", f"Failed to process file:\n{e}")


def main():
    app = StressStrainPredictorApp(model_path="model.pkl")
    app.mainloop()


if __name__ == "__main__":
    main()