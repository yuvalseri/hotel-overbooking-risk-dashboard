import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)
from src.models import CORE_FEATURES, compute_log_loss, predict_positive_proba


def compute_brier_score(y_true, probs):
    """חישוב מדד Brier Score (ממוצע ריבועי ההפרשים בין ההסתברות לתוצאת האמת)."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    return float(brier_score_loss(y_true, probs))


def compute_classification_metrics(y_true, probs, threshold=0.50, eps=1e-6, roc_auc_override=None):
    """חישוב כלל מדדי ההצלחה וספירות מטריצת הבלבול; מדד לא מוגדר מוחזר כ-np.nan."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred_label = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, pred_label, labels=[0, 1]).ravel()

    precision = float(precision_score(y_true, pred_label)) if (tp + fp) > 0 else np.nan
    recall = float(recall_score(y_true, pred_label)) if (tp + fn) > 0 else np.nan
    f1 = float(f1_score(y_true, pred_label)) if (2 * tp + fp + fn) > 0 else np.nan

    if roc_auc_override is not None:
        roc_auc = float(roc_auc_override)
    elif len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, probs))
    else:
        roc_auc = np.nan

    return {
        "log_loss": compute_log_loss(y_true, probs, eps),
        "brier": compute_brier_score(y_true, probs),
        "accuracy": float(accuracy_score(y_true, pred_label)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def compute_reliability_table(y_true, probs, n_bins=10):
    """חישוב עקומת כיול ל-10 רצועות קבועות ברוחב 0.1 כולל 1.0."""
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


def plot_reliability_diagrams(reliability_df, default_model, artifacts_dir):
    """יצירת גרפי Reliability Diagram להשוואת תחזיות גולמיות מול מכוילות מול קו הייחוס."""
    # 1. גרף מפורט עבור מודל ברירת המחדל (כולל התפלגות כמויות בכל טווח)
    df_def = reliability_df[reliability_df["model"] == default_model]
    raw_def = df_def[df_def["stage"] == "raw"].sort_values("bin_index")
    cal_def = df_def[df_def["stage"] == "calibrated"].sort_values("bin_index")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True
    )
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration (y = x)")

    valid_raw = raw_def[raw_def["count"] > 0]
    valid_cal = cal_def[cal_def["count"] > 0]

    ax1.plot(
        valid_raw["mean_predicted"], valid_raw["observed_rate"],
        marker="o", linestyle="--", color="#d95f02", label=f"{default_model} (Raw)"
    )
    ax1.plot(
        valid_cal["mean_predicted"], valid_cal["observed_rate"],
        marker="s", linestyle="-", linewidth=2, color="#1b9e77", label=f"{default_model} (Calibrated)"
    )
    ax1.set_ylabel("Observed Cancellation Rate")
    ax1.set_title(f"Reliability Diagram - {default_model} (Test Set)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    bin_centers = np.linspace(0.05, 0.95, 10)
    ax2.bar(bin_centers - 0.018, raw_def["count"], width=0.035, color="#d95f02", alpha=0.75, label="Raw Count")
    ax2.bar(bin_centers + 0.018, cal_def["count"], width=0.035, color="#1b9e77", alpha=0.75, label="Calibrated Count")
    ax2.set_xlabel("Mean Predicted Probability (10 Bins of Width 0.1)")
    ax2.set_ylabel("Booking Count")
    ax2.set_xticks(np.linspace(0.0, 1.0, 11))
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "reliability_diagram_default.png"), dpi=150)
    plt.close(fig)

    # 2. גרף השוואתי לכל חמשת המודלים (Raw מול Calibrated)
    models = list(reliability_df["model"].unique())
    n_models = len(models)
    fig_all, axes = plt.subplots(1, n_models, figsize=(4.2 * n_models, 4.2), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, m_name in zip(axes, models):
        sub = reliability_df[reliability_df["model"] == m_name]
        r_sub = sub[sub["stage"] == "raw"]
        c_sub = sub[sub["stage"] == "calibrated"]
        r_val = r_sub[r_sub["count"] > 0]
        c_val = c_sub[c_sub["count"] > 0]

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Reference")
        ax.plot(r_val["mean_predicted"], r_val["observed_rate"], "o--", color="#d95f02", label="Raw")
        ax.plot(c_val["mean_predicted"], c_val["observed_rate"], "s-", color="#1b9e77", label="Calibrated")
        ax.set_title(m_name, fontsize=10)
        ax.set_xlabel("Predicted Prob")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Observed Rate")
    axes[-1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "reliability_diagram_all_models.png"), dpi=150)
    plt.close(fig_all)


def compute_permutation_importance(pipe, calibrator, X_test, y_test, eps=1e-6, n_repeats=5, seed=42):
    """חישוב חשיבות פיצ'רים באמצעות ערבוב עמודה מקורית."""
    rng = np.random.default_rng(seed)
    base_raw = predict_positive_proba(pipe, X_test, pos_label=1)
    base_cal = calibrator.predict_proba(base_raw)
    base_loss = compute_log_loss(y_test, base_cal, eps)

    rows = []
    for col in CORE_FEATURES:
        diffs = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            perm_raw = predict_positive_proba(pipe, X_perm, pos_label=1)
            perm_cal = calibrator.predict_proba(perm_raw)
            perm_loss = compute_log_loss(y_test, perm_cal, eps)
            diffs.append(perm_loss - base_loss)

        rows.append({
            "feature": col,
            "mean_log_loss_increase": float(np.mean(diffs)),
            "std_log_loss_increase": float(np.std(diffs))
        })

    return pd.DataFrame(rows).sort_values("mean_log_loss_increase", ascending=False)


def generate_test_predictions(df, bundle, config):
    """
    הפקת תחזיות עיוורות על קבוצת ה-Test ללא חשיפת עמודת המטרה (y).
    מחזיר ושומר את predictions_unlabeled.csv עם raw_prob ו-calibrated_prob לכל מודל.
    """
    artifacts_dir = config["artifacts_dir"]
    meta_cols = [
        "booking_id", "split", "hotel", "scheduled_arrival_date",
        "inferred_entry_date", "arrival_date_month", "arrival_day_of_week",
        "lead_time", "market_segment", "customer_type"
    ]
    allowed_cols = list(dict.fromkeys(meta_cols + CORE_FEATURES))

    test_unlabeled = df[df["split"] == "test"][allowed_cols].copy().reset_index(drop=True)
    X_test = test_unlabeled[CORE_FEATURES].copy()

    all_preds = []
    for model_name, info in bundle["models"].items():
        pipe = info["pipeline"]
        calibrator = info["calibrator"]

        raw_probs = predict_positive_proba(pipe, X_test, pos_label=1)
        cal_probs = calibrator.predict_proba(raw_probs)
        pred_label = (cal_probs >= 0.50).astype(int)

        df_m = test_unlabeled[meta_cols].copy()
        df_m["model"] = model_name
        df_m["raw_prob"] = raw_probs
        df_m["calibrated_prob"] = cal_probs
        df_m["default_pred"] = pred_label
        all_preds.append(df_m)

    preds_unlabeled_df = pd.concat(all_preds, ignore_index=True)
    preds_unlabeled_df.to_csv(os.path.join(artifacts_dir, "predictions_unlabeled.csv"), index=False)
    return preds_unlabeled_df


def evaluate_test_predictions(preds_unlabeled_df, df, bundle, config):
    """
    צירוף תוויות האמת ל-predictions.csv וחישוב מדדי הערכה, השוואת כיול, דיאגרמות אמינות וחשיבות מאפיינים.
    """
    artifacts_dir = config["artifacts_dir"]
    eps = config["epsilon"]
    seed = config["random_seed"]

    test_truth = df[df["split"] == "test"][["booking_id", "y"]].copy().reset_index(drop=True)
    y_test = test_truth["y"].values
    n_test = len(test_truth)

    preds_df = preds_unlabeled_df.merge(test_truth, on="booking_id", how="inner")

    constant_rate = bundle["constant_rate"]
    default_model = bundle["default_model"]

    metrics_rows = []
    reliability_rows = []

    # 1. הערכת קו הבסיס הקבוע (Constant-rate Baseline)
    const_probs = np.full(n_test, constant_rate, dtype=float)
    const_m = compute_classification_metrics(y_test, const_probs, threshold=0.50, eps=eps, roc_auc_override=0.5)

    metrics_rows.append({
        "model": "Constant Reference",
        "setting": f"train_rate={constant_rate:.4f}",
        "is_default": False,
        "test_n": n_test,
        "fit_time_sec": 0.0,
        "raw_log_loss": const_m["log_loss"],
        "calibrated_log_loss": const_m["log_loss"],
        "log_loss_diff": 0.0,
        "raw_brier": const_m["brier"],
        "calibrated_brier": const_m["brier"],
        "brier_diff": 0.0,
        "calibration_improved": False,
        "accuracy": const_m["accuracy"],
        "precision": const_m["precision"],
        "recall": const_m["recall"],
        "f1": const_m["f1"],
        "roc_auc": const_m["roc_auc"],
        "tp": const_m["tp"], "fp": const_m["fp"], "tn": const_m["tn"], "fn": const_m["fn"]
    })

    # 2. הערכת חמשת המודלים על התחזיות שנשמרו והשוואת לפני/אחרי כיול
    for model_name, info in bundle["models"].items():
        df_m = preds_df[preds_df["model"] == model_name].sort_values("booking_id").reset_index(drop=True)
        y_m = df_m["y"].values
        raw_probs = df_m["raw_prob"].values
        cal_probs = df_m["calibrated_prob"].values

        raw_loss = compute_log_loss(y_m, raw_probs, eps)
        raw_brier = compute_brier_score(y_m, raw_probs)
        cal_m = compute_classification_metrics(y_m, cal_probs, threshold=0.50, eps=eps)

        loss_diff = cal_m["log_loss"] - raw_loss
        brier_diff = cal_m["brier"] - raw_brier

        metrics_rows.append({
            "model": model_name,
            "setting": info["setting"],
            "is_default": (model_name == default_model),
            "test_n": len(df_m),
            "fit_time_sec": round(info["fit_time_sec"], 4),
            "raw_log_loss": raw_loss,
            "calibrated_log_loss": cal_m["log_loss"],
            "log_loss_diff": loss_diff,
            "raw_brier": raw_brier,
            "calibrated_brier": cal_m["brier"],
            "brier_diff": brier_diff,
            "calibration_improved": bool(loss_diff < 0 and brier_diff < 0),
            "accuracy": cal_m["accuracy"],
            "precision": cal_m["precision"],
            "recall": cal_m["recall"],
            "f1": cal_m["f1"],
            "roc_auc": cal_m["roc_auc"],
            "tp": cal_m["tp"], "fp": cal_m["fp"], "tn": cal_m["tn"], "fn": cal_m["fn"]
        })

        rel_raw = compute_reliability_table(y_m, raw_probs)
        rel_raw["model"] = model_name
        rel_raw["stage"] = "raw"

        rel_cal = compute_reliability_table(y_m, cal_probs)
        rel_cal["model"] = model_name
        rel_cal["stage"] = "calibrated"

        reliability_rows.extend([rel_raw, rel_cal])

    metrics_df = pd.DataFrame(metrics_rows)
    reliability_df = pd.concat(reliability_rows, ignore_index=True)

    # יצירת גרפי Reliability Diagram ושמירתם ב-artifacts/
    plot_reliability_diagrams(reliability_df, default_model, artifacts_dir)

    # חישוב חשיבות פיצ'רים למודל ברירת המחדל
    X_test_eval = df[df["split"] == "test"][CORE_FEATURES].reset_index(drop=True)
    def_info = bundle["models"][default_model]
    imp_df = compute_permutation_importance(
        def_info["pipeline"], def_info["calibrator"], X_test_eval, y_test, eps=eps, seed=seed
    )
    imp_df["model"] = default_model

    preds_df.to_csv(os.path.join(artifacts_dir, "predictions.csv"), index=False)
    metrics_df.to_csv(os.path.join(artifacts_dir, "metrics.csv"), index=False)
    reliability_df.to_csv(os.path.join(artifacts_dir, "reliability.csv"), index=False)
    imp_df.to_csv(os.path.join(artifacts_dir, "feature_importance.csv"), index=False)

    return preds_df, metrics_df, reliability_df, imp_df


def compute_dynamic_confusion_matrix(
    predictions_df: pd.DataFrame,
    model_name: str,
    threshold: float = 0.50,
    prob_col: str = "calibrated_prob",
) -> dict:
    """Computes confusion matrix counts and Precision/Recall/F1/Accuracy for a model and threshold."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be within [0.0, 1.0], got {threshold}")

    required_cols = {"model", "y", prob_col}
    missing = required_cols - set(predictions_df.columns)
    if missing:
        raise ValueError(f"predictions_df is missing required columns: {sorted(missing)}")

    subset = predictions_df[predictions_df["model"] == model_name].copy()
    if subset.empty:
        available = sorted(predictions_df["model"].unique().tolist())
        raise ValueError(f"Model '{model_name}' not found. Available models: {available}")

    y_true = subset["y"].astype(int).to_numpy()
    probs = subset[prob_col].astype(float).to_numpy()
    y_pred = (probs >= float(threshold)).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total_samples = int(len(y_true))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    if np.isnan(precision) or (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = float(2.0 * precision * recall / (precision + recall))
    accuracy = float((tp + tn) / total_samples) if total_samples > 0 else 0.0

    confusion_table = pd.DataFrame(
        [
            {"Actual \\ Predicted": "Actual 1 (Canceled)", "Predicted 1 (Cancel)": tp, "Predicted 0 (Arrive)": fn},
            {"Actual \\ Predicted": "Actual 0 (Arrived)", "Predicted 1 (Cancel)": fp, "Predicted 0 (Arrive)": tn},
        ]
    )

    return {
        "model": model_name,
        "prob_col": prob_col,
        "threshold": round(float(threshold), 4),
        "total_samples": total_samples,
        "actual_positives": int(tp + fn),
        "actual_negatives": int(tn + fp),
        "predicted_positives": int(tp + fp),
        "predicted_negatives": int(tn + fn),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "confusion_table": confusion_table,
    }


def evaluate_all_models(df, bundle, config):
    """מעטפת תאימות המריצה תחילה יצירת תחזיות עיוורות ורק לאחריה הערכה."""
    preds_unlabeled_df = generate_test_predictions(df, bundle, config)
    return evaluate_test_predictions(preds_unlabeled_df, df, bundle, config)

def evaluate_threshold_costs(
    predictions_df: pd.DataFrame,
    fp_cost: float,
    fn_cost: float,
    user_threshold: float = 0.50,
    prob_col: str = "calibrated_prob",
    models: list[str] | None = None,
) -> pd.DataFrame:
    """Computes total and per-booking classification costs across models for default (0.50), user, and cost-optimal thresholds."""
    if fp_cost < 0 or fn_cost < 0:
        raise ValueError(f"Costs must be non-negative, got fp_cost={fp_cost}, fn_cost={fn_cost}")
    if (fp_cost + fn_cost) <= 0:
        raise ValueError("Sum of fp_cost and fn_cost must be strictly positive.")
    if not (0.0 <= user_threshold <= 1.0):
        raise ValueError(f"user_threshold must be within [0.0, 1.0], got {user_threshold}")

    required_cols = {"model", "y", prob_col}
    missing = required_cols - set(predictions_df.columns)
    if missing:
        raise ValueError(f"predictions_df is missing required columns: {sorted(missing)}")

    # Theoretical Bayes-optimal threshold for calibrated probabilities
    bayes_opt_threshold = float(fp_cost / (fp_cost + fn_cost))

    available_models = list(dict.fromkeys(predictions_df["model"].tolist()))
    target_models = models if models is not None else available_models

    # Verify identical evaluation sample count across all evaluated models
    sample_counts = {
        m: len(predictions_df[predictions_df["model"] == m]) for m in target_models
    }
    if len(set(sample_counts.values())) > 1:
        raise ValueError(f"Models do not share the same record count: {sample_counts}")

    rows = []
    for model_name in target_models:
        subset = predictions_df[predictions_df["model"] == model_name]
        if subset.empty:
            raise ValueError(f"Model '{model_name}' not found in predictions_df.")

        if "booking_id" in subset.columns:
            subset = subset.sort_values("booking_id")

        y_true = subset["y"].astype(int).to_numpy()
        probs = subset[prob_col].astype(float).to_numpy()
        n_records = len(y_true)

        # Find exact empirical cost-minimizing threshold on this dataset (starting from Bayes optimal)
        candidate_thresholds = np.unique(
            np.clip(np.concatenate(([0.0, bayes_opt_threshold, 1.0], np.round(probs, 4))), 0.0, 1.0)
        )
        best_thr = bayes_opt_threshold
        best_cost = float("inf")
        for thr in candidate_thresholds:
            y_pred_tmp = (probs >= thr).astype(int)
            fp_tmp = int(np.sum((y_true == 0) & (y_pred_tmp == 1)))
            fn_tmp = int(np.sum((y_true == 1) & (y_pred_tmp == 0)))
            cost_tmp = fp_tmp * fp_cost + fn_tmp * fn_cost
            if cost_tmp < best_cost or (np.isclose(cost_tmp, best_cost) and abs(thr - bayes_opt_threshold) < abs(best_thr - bayes_opt_threshold)):
                best_cost = cost_tmp
                best_thr = float(thr)

        threshold_specs = [
            ("default_0.50", 0.50),
            ("user_selected", float(user_threshold)),
            ("cost_optimal", best_thr),
        ]

        for policy_label, thr in threshold_specs:
            y_pred = (probs >= thr).astype(int)
            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            tn = int(np.sum((y_true == 0) & (y_pred == 0)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))

            total_cost = float(fp * fp_cost + fn * fn_cost)
            cost_per_booking = float(total_cost / n_records) if n_records > 0 else 0.0
            precision = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan
            recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

            rows.append(
                {
                    "model": model_name,
                    "policy": policy_label,
                    "threshold": round(thr, 4),
                    "bayes_theoretical_threshold": round(bayes_opt_threshold, 4),
                    "n_records": n_records,
                    "fp_cost_unit": float(fp_cost),
                    "fn_cost_unit": float(fn_cost),
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "total_cost": round(total_cost, 2),
                    "cost_per_booking": round(cost_per_booking, 4),
                    "precision": round(precision, 4) if not np.isnan(precision) else np.nan,
                    "recall": round(recall, 4),
                }
            )

    return pd.DataFrame(rows)