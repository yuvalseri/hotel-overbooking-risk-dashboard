import os
import json
import pandas as pd

MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12
}

def load_and_audit_data(config_path="config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    raw_path = config["raw_data_path"]
    artifacts_dir = config["artifacts_dir"]
    os.makedirs(artifacts_dir, exist_ok=True)

    df = pd.read_csv(raw_path)
    audit_records = []

    def log_audit(step, count, note=""):
        audit_records.append({
            "step": step,
            "remaining_rows": int(count),
            "note": note
        })

    log_audit("1_raw_loaded", len(df), "Total rows loaded from source")

    # בדיקת שורות זהות לחלוטין (לפני הוספת booking_id) ותיעוד ללא מחיקה
    exact_dups = int(df.duplicated().sum())
    log_audit(
        "1b_duplicate_check",
        len(df),
        f"Found {exact_dups} identical-looking rows; retained all (anonymised multi-room bookings)"
    )

    # מזהה ייחודי לכל שורה לצורך מעקב ושחזור
    df = df.reset_index().rename(columns={"index": "booking_id"})

    # אימות עמודת המטרה (y=1 עבור ביטול או No-show, ו-y=0 אחרת)
    valid_target = df["is_canceled"].isin([0, 1])
    df = df[valid_target].copy()
    df["y"] = df["is_canceled"].astype(int)
    log_audit("2_valid_target", len(df), "Valid binary is_canceled flag (0 or 1)")

    # הרכבת תאריך ההגעה המתוכנן ותאריך הסטטוס הסופי
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["scheduled_arrival_date"] = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=df["arrival_month_num"],
            day=df["arrival_date_day_of_month"]
        ),
        errors="coerce"
    )
    df["reservation_status_date"] = pd.to_datetime(df["reservation_status_date"], errors="coerce")

    # הסרת שורות עם שגיאות תאריך או ערכים חסרים בשדות המותרים
    required_cols = config["permitted_raw_features"] + ["scheduled_arrival_date", "reservation_status_date"]
    df = df.dropna(subset=required_cols).copy()
    log_audit("3_valid_dates_and_permitted_fields", len(df), "Removed rows with invalid dates or missing permitted fields")

    # חישוב תאריך הזמנה משוער (Inferred Entry Date)
    df["inferred_entry_date"] = df["scheduled_arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")

    # בדיקת עקביות: תאריך הסטטוס הסופי לא יכול להיות מוקדם מתאריך ההזמנה המשוער
    consistent_dates = df["reservation_status_date"] >= df["inferred_entry_date"]
    df = df[consistent_dates].copy()
    log_audit("4_status_after_entry", len(df), "Removed rows where reservation_status_date < inferred_entry_date")

    # סינון לפי טווח Lead Time (0 עד 90 ימים)
    lt_min = config["eligible_lead_time_min"]
    lt_max = config["eligible_lead_time_max"]
    df = df[(df["lead_time"] >= lt_min) & (df["lead_time"] <= lt_max)].copy()
    log_audit("5_eligible_lead_time", len(df), f"Filtered lead_time in [{lt_min}, {lt_max}]")

    # סינון לפי טווח תאריכי הזמנה משוערים (2015-07-01 עד 2017-05-31)
    entry_start = pd.to_datetime(config["eligible_entry_start"])
    entry_end = pd.to_datetime(config["eligible_entry_end"])
    df = df[(df["inferred_entry_date"] >= entry_start) & (df["inferred_entry_date"] <= entry_end)].copy()
    log_audit("6_eligible_entry_window", len(df), f"Filtered inferred_entry_date in [{config['eligible_entry_start']}, {config['eligible_entry_end']}]")

    # הוספת פיצ'ר יום בשבוע של ההגעה
    df["arrival_day_of_week"] = df["scheduled_arrival_date"].dt.day_name()

    df["is_weekend"] = df["arrival_day_of_week"].isin(["Friday", "Saturday"]).astype(int).astype(str)
    df["lead_time_bucket"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90],
        labels=["last_minute_0_7", "medium_8_30", "early_31_90"]
    ).astype(str)

    # חלוקה כרונולוגית ואכיפת חוק הבשלת תווית (Label Maturity)
    df["split"] = "unassigned"
    splits_cfg = config["splits"]

    for split_name, bounds in splits_cfg.items():
        s_start = pd.to_datetime(bounds["start"])
        s_end = pd.to_datetime(bounds["end"])
        in_window = (df["inferred_entry_date"] >= s_start) & (df["inferred_entry_date"] <= s_end)

        if bounds["next_period_start"] is not None:
            next_start = pd.to_datetime(bounds["next_period_start"])
            matured = df["reservation_status_date"] < next_start
            valid_split = in_window & matured
            removed_immature = (in_window & ~matured).sum()
            df.loc[valid_split, "split"] = split_name
            log_audit(
                f"7_split_{split_name}",
                valid_split.sum(),
                f"Assigned to {split_name} (excluded {removed_immature} immature labels)"
            )
        else:
            df.loc[in_window, "split"] = split_name
            log_audit(
                f"7_split_{split_name}",
                in_window.sum(),
                f"Assigned to {split_name} (retrospective test labels)"
            )

    df_final = df[df["split"] != "unassigned"].copy()

    # שמירת קובץ הביקורת
    audit_df = pd.DataFrame(audit_records)
    audit_df.to_csv(os.path.join(artifacts_dir, "data_audit.csv"), index=False)

    return df_final, audit_df


if __name__ == "__main__":
    df_clean, audit = load_and_audit_data()
    print(audit.to_string(index=False))
    print("\nCounts & cancellation rate by split:")
    print(df_clean.groupby("split")["y"].agg(["count", "mean"]))