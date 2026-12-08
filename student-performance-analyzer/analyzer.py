"""Core logic for the Student Performance Analyzer.

Dataset: UCI "Student Performance" (Paulo Cortez, 2008), two Portuguese schools.
https://archive.ics.uci.edu/dataset/320/student+performance
License: CC BY 4.0
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
DATA_DIR = Path(__file__).parent / "data"
SUBJECTS = {"math": "student-mat.csv", "portuguese": "student-por.csv"}
PASS_MARK = 10  # Portuguese grading: 0-20, 10 or more is a pass
GRADE_COLS = ["G1", "G2", "G3"]


# ----------------------------------------------------------------- loading
def download_data(dest: Path = DATA_DIR) -> None:
    """Download and extract the two CSVs into `dest` (handles nested zips)."""
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))

    def extract(z: zipfile.ZipFile) -> None:
        for name in z.namelist():
            if name.endswith(".csv"):
                (dest / Path(name).name).write_bytes(z.read(name))
            elif name.endswith(".zip"):
                extract(zipfile.ZipFile(io.BytesIO(z.read(name))))

    extract(outer)


def load_data(subject: str = "math", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load one subject's data, downloading it first if needed."""
    path = Path(data_dir) / SUBJECTS[subject]
    if not path.exists():
        download_data(Path(data_dir))
    df = pd.read_csv(path, sep=";")
    df["passed"] = (df["G3"] >= PASS_MARK).astype(int)
    return df


# -------------------------------------------------------------------- EDA
def summary(df: pd.DataFrame) -> dict:
    return {
        "students": len(df),
        "mean_final_grade": round(df["G3"].mean(), 2),
        "pass_rate": round(df["passed"].mean() * 100, 1),
        "mean_absences": round(df["absences"].mean(), 2),
        "missing_values": int(df.isna().sum().sum()),
    }


def group_means(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Mean final grade and pass rate for each value of a feature."""
    return (df.groupby(by)
              .agg(students=("G3", "size"),
                   mean_G3=("G3", "mean"),
                   pass_rate=("passed", "mean"))
              .round(2)
              .reset_index())


def top_correlations(df: pd.DataFrame, n: int = 10) -> pd.Series:
    """Numeric features most correlated with G3 (excluding G3 itself)."""
    num = df.select_dtypes("number").drop(columns=["passed"])
    return num.corr()["G3"].drop("G3").sort_values(key=abs, ascending=False).head(n)


# --------------------------------------------------------------- modelling
def _features(df: pd.DataFrame, use_prior_grades: bool):
    drop = ["G3", "passed"] + ([] if use_prior_grades else ["G1", "G2"])
    X = df.drop(columns=drop)
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes("number").columns.tolist()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return X, pre


def train_models(df: pd.DataFrame, use_prior_grades: bool = True, seed: int = 42):
    """Train regression (G3) and classification (pass/fail) models.

    use_prior_grades=False drops G1/G2, which is the harder and more useful
    setting: predicting from habits and background, not from earlier grades.
    """
    X, pre = _features(df, use_prior_grades)
    Xtr, Xte, ytr, yte, ptr, pte = train_test_split(
        X, df["G3"], df["passed"], test_size=0.25, random_state=seed,
        stratify=df["passed"])

    reg_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=seed),
    }
    clf_models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed),
    }

    rows, fitted = [], {}
    for name, m in reg_models.items():
        pipe = Pipeline([("pre", pre), ("model", m)]).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append({"task": "regression (G3)", "model": name,
                     "MAE": round(mean_absolute_error(yte, pred), 2),
                     "R2": round(r2_score(yte, pred), 3)})
        fitted[("reg", name)] = pipe
    for name, m in clf_models.items():
        pipe = Pipeline([("pre", pre), ("model", m)]).fit(Xtr, ptr)
        pred = pipe.predict(Xte)
        rows.append({"task": "classification (pass/fail)", "model": name,
                     "Accuracy": round(accuracy_score(pte, pred), 3),
                     "F1": round(f1_score(pte, pred), 3)})
        fitted[("clf", name)] = pipe

    # naive baseline so scores have context
    base_mae = round(mean_absolute_error(yte, np.full(len(yte), ytr.mean())), 2)
    base_acc = round(max(ptr.mean(), 1 - ptr.mean()), 3)
    rows.append({"task": "regression (G3)", "model": "Baseline (mean)", "MAE": base_mae})
    rows.append({"task": "classification (pass/fail)", "model": "Baseline (majority)",
                 "Accuracy": base_acc})
    return pd.DataFrame(rows), fitted, (Xte, yte, pte)


def feature_importance(fitted_rf: Pipeline, n: int = 12) -> pd.Series:
    names = fitted_rf.named_steps["pre"].get_feature_names_out()
    imp = fitted_rf.named_steps["model"].feature_importances_
    names = [s.split("__", 1)[1] for s in names]
    return pd.Series(imp, index=names).sort_values(ascending=False).head(n)


def predict_student(pipe_reg: Pipeline, pipe_clf: Pipeline, profile: pd.DataFrame):
    """Predict G3 and pass probability for a one-row profile DataFrame."""
    grade = float(np.clip(pipe_reg.predict(profile)[0], 0, 20))
    p_pass = float(pipe_clf.predict_proba(profile)[0][1])
    return grade, p_pass
