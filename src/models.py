import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

CORE_FEATURES = [
    "hotel",
    "arrival_date_month",
    "arrival_day_of_week",
    "lead_time",
    "market_segment",
    "customer_type",
    "is_weekend",
    "lead_time_bucket"
]

SMALL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "arrival_day_of_week",
    "lead_time"
]


def predict_positive_proba(pipe, X, pos_label=1):
    """חילוץ הסתברות מפורשת למחלקה 1 לפי אינדקס classes_ למניעת היפוך מחלקות."""
    proba = pipe.predict_proba(X)
    classes = list(pipe.classes_)
    pos_idx = classes.index(pos_label)
    return proba[:, pos_idx]


def compute_log_loss(y_true, probs, eps=1e-6):
    """חישוב Log-loss עם חיתוך הסתברויות למניעת ערכי קיצון."""
    y_true = np.asarray(y_true, dtype=float)
    q = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(q) + (1.0 - y_true) * np.log(1.0 - q)))


def build_preprocessor(feature_list):
    """בניית טרנספורמציה שלומדת השלמת חסרים ונרמול אך ורק מנתוני האימון."""
    num_cols = [c for c in feature_list if c == "lead_time"]
    cat_cols = [c for c in feature_list if c != "lead_time"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ]
    )


class SigmoidCalibrator:
    """כיול הסתברויות באמצעות התאמת רגרסיה לוגיסטית על ה-Log-odds."""
    def __init__(self, eps=1e-6):
        self.eps = eps
        self.lr = LogisticRegression(penalty=None, solver="lbfgs")

    def _to_log_odds(self, probs):
        q = np.clip(probs, self.eps, 1.0 - self.eps)
        return np.log(q / (1.0 - q)).reshape(-1, 1)

    def fit(self, raw_probs, y_true):
        z = self._to_log_odds(raw_probs)
        self.lr.fit(z, y_true)
        return self

    def predict_proba(self, raw_probs):
        z = self._to_log_odds(raw_probs)
        return predict_positive_proba(self.lr, z, pos_label=1)


def train_tune_and_calibrate(df, config):
    seed = config["random_seed"]
    eps = config["epsilon"]
    artifacts_dir = config["artifacts_dir"]
    os.makedirs(artifacts_dir, exist_ok=True)

    train_df = df[df["split"] == "train"].copy()
    tuning_df = df[df["split"] == "tuning"].copy()
    cal_df = df[df["split"] == "calibration"].copy()

    y_train = train_df["y"].values
    y_tuning = tuning_df["y"].values
    y_cal = cal_df["y"].values

    # קו בסיס קבוע: שיעור הביטולים בסט האימון
    constant_rate = float(np.mean(y_train))

    # 1. השוואת תרומת הקטגוריות (Small vs Full Core) עם Logistic Regression
    ablation_records = []
    for subset_name, feat_cols in [("small_inputs", SMALL_FEATURES), ("full_core_inputs", CORE_FEATURES)]:
        for c_val in [0.01, 0.1, 1.0, 10.0]:
            pipe = Pipeline([
                ("prep", build_preprocessor(feat_cols)),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=seed))
            ])
            t0 = time.time()
            pipe.fit(train_df[feat_cols], y_train)
            fit_time = time.time() - t0
            tuning_probs = predict_positive_proba(pipe, tuning_df[feat_cols], pos_label=1)
            loss = compute_log_loss(y_tuning, tuning_probs, eps)
            ablation_records.append({
                "input_set": subset_name,
                "setting": f"C={c_val}",
                "train_n": len(train_df),
                "tuning_n": len(tuning_df),
                "tuning_log_loss": loss,
                "fit_time_sec": round(fit_time, 4)
            })
    ablation_df = pd.DataFrame(ablation_records)
    ablation_df.to_csv(os.path.join(artifacts_dir, "input_ablation_results.csv"), index=False)

    # 2. הגדרת 5 המסווגים ולפחות 3 קונפיגורציות לכל אחד
    candidate_grids = {
        "Logistic Regression": [
            ("C=0.01", LogisticRegression(C=0.01, max_iter=1000, random_state=seed)),
            ("C=0.1", LogisticRegression(C=0.1, max_iter=1000, random_state=seed)),
            ("C=1.0", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ("C=10.0", LogisticRegression(C=10.0, max_iter=1000, random_state=seed)),
        ],
        "Decision Tree": [
            ("max_depth=4, min_leaf=50", DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=seed)),
            ("max_depth=6, min_leaf=50", DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=seed)),
            ("max_depth=8, min_leaf=100", DecisionTreeClassifier(max_depth=8, min_samples_leaf=100, random_state=seed)),
        ],
        "Random Forest": [
            ("n_trees=100, max_depth=6", RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=30, random_state=seed, n_jobs=-1)),
            ("n_trees=100, max_depth=10", RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=30, random_state=seed, n_jobs=-1)),
            ("n_trees=200, max_depth=10", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=50, random_state=seed, n_jobs=-1)),
        ],
        "XGBoost": [
            ("trees=100, depth=3, lr=0.05", XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=seed, n_jobs=-1)),
            ("trees=150, depth=4, lr=0.05", XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, eval_metric="logloss", random_state=seed, n_jobs=-1)),
            ("trees=100, depth=5, lr=0.10", XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.10, eval_metric="logloss", random_state=seed, n_jobs=-1)),
        ],
        "KNN": [
            ("k=25, uniform", KNeighborsClassifier(n_neighbors=25, weights="uniform", n_jobs=-1)),
            ("k=75, uniform", KNeighborsClassifier(n_neighbors=75, weights="uniform", n_jobs=-1)),
            ("k=150, uniform", KNeighborsClassifier(n_neighbors=150, weights="uniform", n_jobs=-1)),
        ]
    }

    validation_rows = []
    frozen_models = {}

    for model_name, candidates in candidate_grids.items():
        best_loss = float("inf")
        best_entry = None

        for setting_label, clf in candidates:
            pipe = Pipeline([
                ("prep", build_preprocessor(CORE_FEATURES)),
                ("clf", clf)
            ])
            t0 = time.time()
            pipe.fit(train_df[CORE_FEATURES], y_train)
            fit_time = time.time() - t0

            tuning_raw_probs = predict_positive_proba(pipe, tuning_df[CORE_FEATURES], pos_label=1)
            t_loss = compute_log_loss(y_tuning, tuning_raw_probs, eps)

            row = {
                "model": model_name,
                "setting": setting_label,
                "tuning_log_loss": t_loss,
                "fit_time_sec": round(fit_time, 4),
                "selected_for_model": False,
                "is_default_model": False
            }
            validation_rows.append(row)

            # בחירת הקונפיגורציה הטובה ביותר למודל
            if t_loss < best_loss:
                best_loss = t_loss
                best_entry = (row, pipe, fit_time)

        # סימון המועמד שנבחר עבור המודל הנוכחי וכיול ההסתברויות שלו על סט הכיול
        chosen_row, chosen_pipe, chosen_time = best_entry
        chosen_row["selected_for_model"] = True

        cal_raw_probs = predict_positive_proba(chosen_pipe, cal_df[CORE_FEATURES], pos_label=1)
        calibrator = SigmoidCalibrator(eps=eps).fit(cal_raw_probs, y_cal)

        frozen_models[model_name] = {
            "pipeline": chosen_pipe,
            "calibrator": calibrator,
            "setting": chosen_row["setting"],
            "tuning_log_loss": chosen_row["tuning_log_loss"],
            "fit_time_sec": chosen_time,
            "cal_slope": float(calibrator.lr.coef_[0][0]),
            "cal_intercept": float(calibrator.lr.intercept_[0])
        }

    # בחירת מודל ברירת המחדל (הנמוך ביותר ב-tuning_log_loss מבין 5 הנבחרים)
    default_model_name = min(frozen_models.keys(), key=lambda m: frozen_models[m]["tuning_log_loss"])
    for r in validation_rows:
        if r["model"] == default_model_name and r["selected_for_model"]:
            r["is_default_model"] = True

    val_df = pd.DataFrame(validation_rows)
    val_df.to_csv(os.path.join(artifacts_dir, "validation_results.csv"), index=False)

    bundle = {
        "models": frozen_models,
        "default_model": default_model_name,
        "constant_rate": constant_rate,
        "feature_columns": CORE_FEATURES,
        "epsilon": eps
    }
    joblib.dump(bundle, os.path.join(artifacts_dir, "models.joblib"))
    print(f"Saved frozen models. Default model selected: {default_model_name}")
    return bundle, val_df