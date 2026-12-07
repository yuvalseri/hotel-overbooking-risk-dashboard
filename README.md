# hotel-overbooking-risk-dashboard
GOAL: Interactive Streamlit dashboard for predicting hotel booking cancellations and optimizing overbooking decisions using ML models.

> **Work in progress** - ML training, probability calibration, and the cost-aware evaluation layer are built and tested. Next up: room-inventory overbooking simulation and the Streamlit GUI.

Predicts hotel booking cancellations and turns calibrated probabilities (`calibrated_prob`) into cost-aware decisions instead of defaulting to a `0.50` cutoff. Walking a guest (`FP`) and leaving a room empty (`FN`) don't cost the same, so threshold choice only makes sense after calibration.

## Where Things Stand

| Stage | Status | What exists right now |
| :--- | :--- | :--- |
| 1. Data & models | Done | Preprocessing, training, and probability calibration for Logistic Regression, Decision Tree, Random Forest, XGBoost, and KNN (`src/data_pipeline.py`, `src/models.py`) |
| 2. Cost-aware evaluation | Done | Booking-level confusion metrics and threshold cost comparison (`src/evaluation.py`), verified by 5 `pytest` checks on synthetic data (`tests/test_evaluation.py`) |
| 3. Overbooking business layer | Next | Room-capacity decisions (moving from single-booking flags to how many rooms to overbook) saved from `calibrated_prob` alone |
| 4. Post-hoc test scoring | Next | Joining test `y` only after simulation decisions are saved — no retroactive threshold picking |
| 5. Streamlit GUI | Next | Thin UI over `artifacts/`, `evaluation.py`, and the simulation module (sliders for costs, capacity, and threshold) |

## Why This Split Matters

- **Models first, UI last:** evaluation and simulation stay plain Python so they can be unit-tested without Streamlit.
- **Calibration before cutoffs:** the cost-based cutoff `fp_cost / (fp_cost + fn_cost)` only tracks reality when predicted probabilities match actual cancellation rates.
- **Booking flags vs. hotel inventory:** `src/evaluation.py` scores individual bookings. Overbooking happens at the room-capacity level, where unexpected spikes in arrivals - not just the average - drive walk costs.
- **Leakage discipline:** models don't see `y` at inference. Scanning thresholds via `cost_optimal` *does* read `y`, so on the test set the official number comes from the pre-locked decision; `cost_optimal` stays a gap check, not a score.

## What's Implemented (`src/evaluation.py`)

- `compute_dynamic_confusion_matrix` - applies `calibrated_prob >= threshold` for one model and returns `tp`, `fp`, `tn`, `fn`, `precision`, `recall`, `f1`, `accuracy`, `total_samples`, and a 2×2 `confusion_table`. Returns `np.nan` for `precision` and `0.0` for `recall`/`f1` when `tp + fp == 0`.
- `evaluate_threshold_costs` - compares `default_0.50`, `user_selected`, and empirical `cost_optimal` (ties broken toward the cost-based cutoff) on identical records using `fp * fp_cost + fn * fn_cost`.

Costs are runtime parameters, not hardcoded. `TP` and `TN` are modeled as `0`, leaving out revenue, cancellation fees, room-type upgrades, and multi-night stays.

## Repository Layout

```text
hotel-overbooking-risk-dashboard/
├── artifacts/
│   ├── feature_importance.csv
│   ├── input_ablation_results.csv
│   ├── metrics.csv
│   ├── models.joblib
│   ├── predictions.csv
│   ├── reliability.csv
│   └── validation_results.csv
├── src/
│   ├── data_pipeline.py
│   ├── evaluation.py
│   └── models.py
├── tests/
│   └── test_evaluation.py
├── config.json
└── requirements.txt
```

## Run Tests

```bash
python -m pytest -v
```

`tests/test_evaluation.py` checks 5 cases on 6 synthetic bookings: `0.50` counts/metrics, zero-positive edge case, invalid inputs, cost-policy ordering, and cost bounds.

## What's Coming Next

Right now the project stops at single-booking risk scoring. The remaining work turns those probabilities into a room-inventory decision, checks it cleanly against held-out outcomes, and wraps both in a thin UI.

### 1. Blind overbooking simulation (`src/simulation.py`, plain Python)
- **Input:** `calibrated_prob` per booking, room capacity, and runtime costs (`fp_cost`, `fn_cost`) - no `y` column passed in.
- **Decision:** move from per-booking flags to how many extra bookings to accept, accounting for arrival variance rather than just average show-ups.
- **Output:** a saved decision artifact before any test label is touched, plus `pytest` checks mirroring `tests/test_evaluation.py`.

### 2. One-shot test evaluation
- Join held-out `y` onto the saved simulation decisions to measure realized walks, empty rooms, and total cost.
- Compare against fixed baselines (no overbooking; `0.50` cutoff).
- Keep `cost_optimal` threshold scans as a calibration/gap check, not the headline test score.

### 3. Streamlit GUI (`app.py`)
- Thin presentation layer over `artifacts/`, `src/evaluation.py`, and `src/simulation.py` - no business math buried in widget callbacks.
- **Model quality:** reliability diagram and multi-metric comparison across the 5 models.
- **Booking view:** threshold slider wired to `compute_dynamic_confusion_matrix` and `evaluate_threshold_costs`.
- **Inventory view:** capacity and `fp_cost` / `fn_cost` controls showing how the recommended overbooking buffer moves with risk tolerance.

### Still out of scope
Multi-night stays, room-type upgrades, group bookings, cancellation fees, and live PMS integration - each changes the objective beyond single-capacity walk vs. empty-room cost.
