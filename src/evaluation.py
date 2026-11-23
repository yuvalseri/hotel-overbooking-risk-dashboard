import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)
from src.models import CORE_FEATURES, compute_log_loss


def compute_reliability_table(y_true, probs, n_bins=10):
    """חישוב עקומת כיול ל-10 רצועות קבועות ברוחב 0.1 כולל 1.0 (עמוד 10)."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (probs >= low) & (probs < high)
        else:
            mask = (probs >= low) & (probs <= high)

        count = int(np.sum(mask))
        rows.append({
            "bin_index": i,
            "bin_range": f"[{low:.1f}, {high:.1f}{']' if i == n_bins - 1 else ')'}",
            "count": count,
            "mean_predicted": float(np.mean(probs[mask])) if count > 0 else np.nan,
            "observed_rate": float(np.mean(y_true[mask])) if count > 0 else np.nan
        })
    return pd.DataFrame(rows)


def compute_permutation_importance(pipe, calibrator, X_test, y_test, eps=1e-6, n_repeats=5, seed=42):
    """חישוב חשיבות פיצ'רים באמצעות ערבוב עמודה מקורית (עמוד 18)."""
    rng = np.random.default_rng(seed)
    base_raw = pipe.predict_proba(X_test)[:, 1]
    base_cal = calibrator.predict_proba(base_raw)
    base_loss = compute_log_loss(y_test, base_cal, eps)

    rows = []
    for col in CORE_FEATURES:
        diffs = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            perm_raw = pipe.predict_proba(X_perm)[:, 1]
            perm_cal = calibrator.predict_proba(perm_raw)
            perm_loss = compute_log_loss(y_test, perm_cal, eps)
            diffs.append(perm_loss - base_loss)

        rows.append({
            "feature": col,
            "mean_log_loss_increase": float(np.mean(diffs)),
            "std_log_loss_increase": float(np.std(diffs))
        })

    return pd.DataFrame(rows).sort_values("mean_log_loss_increase", ascending=False)


def evaluate_all_models(df, bundle, config):
    """מריץ הערכה מלאה על סט הבדיקה ושומר predictions.csv, metrics.csv וקבצי עזר."""
    artifacts_dir = config["artifacts_dir"]
    eps = config["epsilon"]
    seed = config["random_seed"]

    test_df = df[df["split"] == "test"].copy()
    X_test = test_df[CORE_FEATURES]
    y_test = test_df["y"].values
    n_test = len(test_df)

    constant_rate = bundle["constant_rate"]
    default_model = bundle["default_model"]

    all_preds = []
    metrics_rows = []
    reliability_rows = []

    # 1. הערכת קו הבסיס הקבוע (Constant-rate reference)
    const_probs = np.full(n_test, constant_rate, dtype=float)
    const_pred_label = (const_probs >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, const_pred_label, labels=[0, 1]).ravel()

    metrics_rows.append({
        "model": "Constant Reference",
        "setting": f"train_rate={constant_rate:.4f}",
        "is_default": False,
        "test_n": n_test,
        "fit_time_sec": 0.0,
        "raw_log_loss": compute_log_loss(y_test, const_probs, eps),
        "calibrated_log_loss": compute_log_loss(y_test, const_probs, eps),
        "raw_brier": float(brier_score_loss(y_test, const_probs)),
        "calibrated_brier": float(brier_score_loss(y_test, const_probs)),
        "accuracy": float(accuracy_score(y_test, const_pred_label)),
        "precision": float(precision_score(y_test, const_pred_label, zero_division=0)) if (tp + fp) > 0 else np.nan,
        "recall": float(recall_score(y_test, const_pred_label, zero_division=0)) if (tp + fn) > 0 else np.nan,
        "f1": float(f1_score(y_test, const_pred_label, zero_division=0)) if (2 * tp + fp + fn) > 0 else np.nan,
        "roc_auc": 0.5,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
    })

    # 2. הערכת חמשת המודלים (עמודים 9-10)
    for model_name, info in bundle["models"].items():
        pipe = info["pipeline"]
        calibrator = info["calibrator"]

        raw_probs = pipe.predict_proba(X_test)[:, 1]
        cal_probs = calibrator.predict_proba(raw_probs)
        pred_label = (cal_probs >= 0.50).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, pred_label, labels=[0, 1]).ravel()

        metrics_rows.append({
            "model": model_name,
            "setting": info["setting"],
            "is_default": (model_name == default_model),
            "test_n": n_test,
            "fit_time_sec": round(info["fit_time_sec"], 4),
            "raw_log_loss": compute_log_loss(y_test, raw_probs, eps),
            "calibrated_log_loss": compute_log_loss(y_test, cal_probs, eps),
            "raw_brier": float(brier_score_loss(y_test, raw_probs)),
            "calibrated_brier": float(brier_score_loss(y_test, cal_probs)),
            "accuracy": float(accuracy_score(y_test, pred_label)),
            "precision": float(precision_score(y_test, pred_label)) if (tp + fp) > 0 else np.nan,
            "recall": float(recall_score(y_test, pred_label)) if (tp + fn) > 0 else np.nan,
            "f1": float(f1_score(y_test, pred_label)) if (2 * tp + fp + fn) > 0 else np.nan,
            "roc_auc": float(roc_auc_score(y_test, cal_probs)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
        })

        # שמירת תחזיות ברמת הזמנה
        df_m = test_df[[
            "booking_id", "split", "hotel", "scheduled_arrival_date",
            "inferred_entry_date", "arrival_date_month", "arrival_day_of_week",
            "lead_time", "market_segment", "customer_type", "y"
        ]].copy()
        df_m["model"] = model_name
        df_m["raw_prob"] = raw_probs
        df_m["calibrated_prob"] = cal_probs
        df_m["default_pred"] = pred_label
        all_preds.append(df_m)

        # חישוב עקומות כיול (לפני ואחרי כיול)
        rel_raw = compute_reliability_table(y_test, raw_probs)
        rel_raw["model"] = model_name
        rel_raw["stage"] = "raw"

        rel_cal = compute_reliability_table(y_test, cal_probs)
        rel_cal["model"] = model_name
        rel_cal["stage"] = "calibrated"

        reliability_rows.extend([rel_raw, rel_cal])

    preds_df = pd.concat(all_preds, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)
    reliability_df = pd.concat(reliability_rows, ignore_index=True)

    # חישוב חשיבות פיצ'רים למודל ברירת המחדל (עמוד 18)
    def_info = bundle["models"][default_model]
    imp_df = compute_permutation_importance(
        def_info["pipeline"], def_info["calibrator"], X_test, y_test, eps=eps, seed=seed
    )
    imp_df["model"] = default_model

    preds_df.to_csv(os.path.join(artifacts_dir, "predictions.csv"), index=False)
    metrics_df.to_csv(os.path.join(artifacts_dir, "metrics.csv"), index=False)
    reliability_df.to_csv(os.path.join(artifacts_dir, "reliability.csv"), index=False)
    imp_df.to_csv(os.path.join(artifacts_dir, "feature_importance.csv"), index=False)

    return preds_df, metrics_df, reliability_df, imp_df