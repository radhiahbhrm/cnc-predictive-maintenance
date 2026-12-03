"""Shared pipeline for the FYP: Predictive Maintenance for CNC Milling Machines.

Every dataset notebook calls these functions, so all datasets are treated identically:
load -> prepare (+3 engineered features) -> split 70/15/15 -> scale + SMOTE (train only)
-> tune on validation -> choose alert threshold on validation -> final test once.
"""
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             ConfusionMatrixDisplay, roc_curve)
from imblearn.over_sampling import SMOTE

RS = 42
TEAL, NAVY = "#51B2BA", "#183685"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUM = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
DATASETS = {
    "AI4I":        ("data/ai4i2020.csv", "ai4i"),
    "Synthetic A": ("data/synthetic_cnc_A.csv", "synthetic_a"),
    "Synthetic B": ("data/synthetic_cnc_B.csv", "synthetic_b"),
}
GRIDS = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=RS), {"C": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (RandomForestClassifier(random_state=RS, n_jobs=-1),
                      {"n_estimators": [100, 200, 300], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 5]}),
    "SVM": (SVC(probability=True, random_state=RS), {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=RS),
                          {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3, 5]}),
}
MODEL_NAMES = list(GRIDS)
MIN_RECALL = 0.85          # the alert threshold must still catch at least this share of failures (validation)
ENGINEERED = ["Temp gap [K]", "Power [W]", "Wear x torque [min.Nm]"]
tag_of = lambda s: s.lower().replace(" ", "_")


def ensure_dirs():
    for d in ("figures", "models", "results"):
        Path(d).mkdir(exist_ok=True)


# ---------------------------------------------------------------- load and check
def load_data(name):
    return pd.read_csv(DATASETS[name][0])


def quality_report(df):
    """Missing values, duplicates, constant columns, outliers (IQR) and label consistency."""
    outliers = 0
    for c in NUM:
        q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
        outliers += int(((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).sum())
    mismatch = ((df[MODES].sum(axis=1) > 0) != (df["Machine failure"] == 1)).sum()
    return pd.Series({
        "Rows": len(df), "Columns": df.shape[1],
        "Missing values": int(df.isnull().sum().sum()),
        "Duplicate rows": int(df.duplicated().sum()),
        "Duplicate IDs": int(df["Product ID"].duplicated().sum()),
        "Constant columns": int(sum(df[c].nunique() == 1 for c in df.columns)),
        "Outlier values (IQR)": outliers,
        "Flag/mode mismatches": int(mismatch),
        "Failures": int(df["Machine failure"].sum()),
        "Failure rate %": round(100 * df["Machine failure"].mean(), 2)}, dtype=object)


# ---------------------------------------------------------------- prepare, split, scale, SMOTE
def add_features(d):
    """Three features built from the sensor readings, matching the physical failure causes (Matzka, 2020):
    heat dissipation (temperature gap), power failure (power = torque x angular speed), overstrain (wear x torque)."""
    d = d.copy()
    d["Temp gap [K]"] = d["Process temperature [K]"] - d["Air temperature [K]"]
    d["Power [W]"] = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * 2 * np.pi / 60
    d["Wear x torque [min.Nm]"] = d["Tool wear [min]"] * d["Torque [Nm]"]
    return d


def prepare(df):
    """Drop identifiers and failure-mode columns (they leak the target); encode Type L<M<H; add engineered features."""
    d = df.drop(columns=["UDI", "Product ID"] + MODES).copy()
    d["Type"] = d["Type"].map({"L": 0, "M": 1, "H": 2})
    d = add_features(d)
    return d.drop(columns="Machine failure"), d["Machine failure"]


def prepare_data(name):
    """Full preparation for one dataset. Returns a dict `d` used by every later function."""
    ensure_dirs()
    tag = DATASETS[name][1]
    X, y = prepare(load_data(name))
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RS)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RS)
    split = pd.DataFrame({"Rows": [len(y_tr), len(y_va), len(y_te)],
                          "Failures": [int(y_tr.sum()), int(y_va.sum()), int(y_te.sum())],
                          "Failure %": [round(100 * y_tr.mean(), 2), round(100 * y_va.mean(), 2), round(100 * y_te.mean(), 2)]},
                         index=["Train (70%)", "Validation (15%)", "Test (15%)"])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)            # fitted on train only
    X_va_s, X_te_s = scaler.transform(X_va), scaler.transform(X_te)
    X_res, y_res = SMOTE(random_state=RS).fit_resample(X_tr_s, y_tr)   # train only
    joblib.dump(scaler, f"models/{tag}_scaler.joblib")
    return {"name": name, "tag": tag, "columns": list(X.columns), "split": split,
            "X_train_res": X_res, "y_train_res": y_res,
            "X_val": X_va_s, "y_val": y_va, "X_test": X_te_s, "y_test": y_te,
            "before_smote": y_tr.value_counts().to_dict(), "after_smote": pd.Series(y_res).value_counts().to_dict()}


# ---------------------------------------------------------------- tune, train, evaluate
def tune_model(model_name, d, top=5):
    """Grid search: train on the SMOTE-resampled train set, score on the real validation set (recall)."""
    est, grid = GRIDS[model_name]
    X_tv = np.vstack([d["X_train_res"], d["X_val"]])
    y_tv = np.concatenate([d["y_train_res"], d["y_val"]])
    fold = np.concatenate([np.full(len(d["X_train_res"]), -1), np.full(len(d["X_val"]), 0)])
    t0 = time.time()
    gs = GridSearchCV(est, grid, scoring="recall", cv=PredefinedSplit(fold), n_jobs=-1, refit=False).fit(X_tv, y_tv)
    table = (pd.DataFrame(gs.cv_results_)[["params", "mean_test_score"]]
             .rename(columns={"mean_test_score": "validation recall"})
             .sort_values("validation recall", ascending=False).head(top).reset_index(drop=True))
    table["validation recall"] = table["validation recall"].round(3)
    print(f"{model_name}: best settings {gs.best_params_} | validation recall {gs.best_score_:.3f} | {time.time() - t0:.0f}s")
    return gs.best_params_, table


def choose_threshold(model, d, min_recall=MIN_RECALL):
    """Alert threshold chosen on the VALIDATION set: the highest F1 among thresholds that still catch
    at least `min_recall` of failures. Falls back to 0.50 if no threshold reaches that recall."""
    prob = model.predict_proba(d["X_val"])[:, 1]
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = prob >= t
        if recall_score(d["y_val"], pred) >= min_recall:
            f1 = f1_score(d["y_val"], pred)
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
    return best_t


def predict(model, X):
    """Alert (0/1) using the model's tuned threshold (0.50 if none was set)."""
    return (model.predict_proba(X)[:, 1] >= getattr(model, "threshold_", 0.5)).astype(int)


def fit_final(model_name, best_params, d):
    """Train with the best settings on the training set only, choose the alert threshold on validation, then save."""
    est = GRIDS[model_name][0]
    model = est.__class__(**{**est.get_params(), **best_params}).fit(d["X_train_res"], d["y_train_res"])
    model.threshold_ = choose_threshold(model, d)
    print(f"{model_name}: alert threshold {model.threshold_:.2f} (chosen on validation)")
    joblib.dump(model, f"models/{d['tag']}_{tag_of(model_name)}.joblib")
    path = Path(f"models/{d['tag']}_thresholds.json")
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved[model_name] = model.threshold_
    path.write_text(json.dumps(saved, indent=2))
    return model


def metrics(model, X, y):
    pred, prob = predict(model, X), model.predict_proba(X)[:, 1]
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, prob)}


def show_validation(model_name, model, d):
    """Validation metrics and confusion matrix for one model."""
    m = {k: round(v, 3) for k, v in metrics(model, d["X_val"], d["y_val"]).items()}
    print(f"{model_name} (validation): {m}")
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ConfusionMatrixDisplay.from_predictions(d["y_val"], predict(model, d["X_val"]), display_labels=["Normal", "Failure"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{d['name']}: {model_name} (validation)")
    plt.tight_layout(); plt.show()
    return m


# ---------------------------------------------------------------- test figures and saving
def test_figures(models, d):
    """Confusion matrices, ROC curves and feature importance on the TEST set; saved to figures/."""
    name, tag = d["name"], d["tag"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (k, m) in zip(axes.flat, models.items()):
        ConfusionMatrixDisplay.from_predictions(d["y_test"], predict(m, d["X_test"]), display_labels=["Normal", "Failure"],
                                                cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"{k} (threshold {getattr(m, 'threshold_', 0.5):.2f})")
    plt.suptitle(f"{name}: Confusion Matrices (Test Set)"); plt.tight_layout()
    plt.savefig(f"figures/{tag}_confusion_test.png", dpi=300); plt.show()
    plt.figure(figsize=(6.5, 5.5))
    for k, m in models.items():
        pr = m.predict_proba(d["X_test"])[:, 1]; f, t, _ = roc_curve(d["y_test"], pr)
        plt.plot(f, t, label=f"{k} (AUC={roc_auc_score(d['y_test'], pr):.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{name}: ROC Curves (Test Set)"); plt.legend(); plt.tight_layout()
    plt.savefig(f"figures/{tag}_roc_test.png", dpi=300); plt.show()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, k in zip(axes, ["Random Forest", "Gradient Boosting"]):
        pd.Series(models[k].feature_importances_, index=d["columns"]).sort_values().plot(kind="barh", color=TEAL, ax=ax)
        ax.set_title(f"{name}: {k}")
    plt.tight_layout(); plt.savefig(f"figures/{tag}_importance.png", dpi=300); plt.show()


def save_results(d, val_rows, test_rows):
    """Write this dataset's validation and test tables to results/."""
    val = pd.DataFrame(val_rows).T.round(3); test = pd.DataFrame(test_rows).T.round(3)
    for df in (val, test): df.index.name = "Model"
    val.to_csv(f"results/{d['tag']}_val.csv"); test.to_csv(f"results/{d['tag']}_test.csv")
    return val, test
