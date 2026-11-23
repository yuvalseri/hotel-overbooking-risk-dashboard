import os
import json
import argparse
from src.data_pipeline import load_and_audit_data
from src.models import train_tune_and_calibrate
from src.evaluation import evaluate_all_models


def main(config_path="config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    artifacts_dir = config["artifacts_dir"]
    os.makedirs(artifacts_dir, exist_ok=True)

    print("1/3 Running data audit and chronological splitting...")
    df_clean, audit_df = load_and_audit_data(config_path)
    cols_to_save = [
        "booking_id", "split", "hotel", "scheduled_arrival_date",
        "inferred_entry_date", "arrival_date_year", "arrival_date_month",
        "arrival_day_of_week", "lead_time", "market_segment", "customer_type", "y"
    ]
    df_clean[cols_to_save].to_csv(os.path.join(artifacts_dir, "filtered_bookings.csv"), index=False)

    print("2/3 Training, tuning, and calibrating 5 classifiers...")
    bundle, val_df = train_tune_and_calibrate(df_clean, config)

    print("3/3 Evaluating models on final test period...")
    preds_df, metrics_df, reliability_df, imp_df = evaluate_all_models(df_clean, bundle, config)
    print("\n--- Final Test Metrics (Calibrated, threshold=0.50) ---")
    print(metrics_df[["model", "is_default", "calibrated_log_loss", "calibrated_brier", "roc_auc", "accuracy", "f1"]].to_string(index=False))
    print(f"\nDone! Artifacts saved to '{artifacts_dir}/'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate hotel overbooking models.")
    parser.add_argument("--config", type=str, default="config.json", help="Path to configuration file")
    args = parser.parse_args()
    main(args.config)