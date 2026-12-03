import numpy as np
import pandas as pd
import pytest

from src.evaluation import compute_dynamic_confusion_matrix, evaluate_threshold_costs


@pytest.fixture
def synthetic_predictions() -> pd.DataFrame:
    """Small synthetic dataset (6 bookings) to test evaluation without touching test labels."""
    return pd.DataFrame(
        [
            # Model A: well-separated probabilities
            {"booking_id": 1, "model": "Model_A", "y": 1, "calibrated_prob": 0.90},
            {"booking_id": 2, "model": "Model_A", "y": 1, "calibrated_prob": 0.60},
            {"booking_id": 3, "model": "Model_A", "y": 1, "calibrated_prob": 0.30},
            {"booking_id": 4, "model": "Model_A", "y": 0, "calibrated_prob": 0.70},
            {"booking_id": 5, "model": "Model_A", "y": 0, "calibrated_prob": 0.20},
            {"booking_id": 6, "model": "Model_A", "y": 0, "calibrated_prob": 0.10},
            # Model B: less sharp probabilities on the exact same 6 records
            {"booking_id": 1, "model": "Model_B", "y": 1, "calibrated_prob": 0.55},
            {"booking_id": 2, "model": "Model_B", "y": 1, "calibrated_prob": 0.52},
            {"booking_id": 3, "model": "Model_B", "y": 1, "calibrated_prob": 0.45},
            {"booking_id": 4, "model": "Model_B", "y": 0, "calibrated_prob": 0.48},
            {"booking_id": 5, "model": "Model_B", "y": 0, "calibrated_prob": 0.40},
            {"booking_id": 6, "model": "Model_B", "y": 0, "calibrated_prob": 0.35},
        ]
    )


def test_dynamic_confusion_matrix_standard_threshold(synthetic_predictions):
    """Checks TP/FP/TN/FN counts and Precision/Recall/Accuracy at default threshold 0.50."""
    res = compute_dynamic_confusion_matrix(synthetic_predictions, model_name="Model_A", threshold=0.50)

    assert res["total_samples"] == 6
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["tn"] == 2
    assert res["fn"] == 1
    assert np.isclose(res["precision"], 2 / 3)
    assert np.isclose(res["recall"], 2 / 3)
    assert np.isclose(res["accuracy"], 4 / 6)


def test_dynamic_confusion_matrix_extreme_threshold_zero_division(synthetic_predictions):
    """Ensures no ZeroDivisionError when threshold is so high (0.99) that no positives are predicted."""
    res = compute_dynamic_confusion_matrix(synthetic_predictions, model_name="Model_A", threshold=0.99)

    assert res["tp"] == 0
    assert res["fp"] == 0
    assert res["fn"] == 3
    assert res["tn"] == 3
    assert np.isnan(res["precision"])
    assert res["recall"] == 0.0
    assert res["f1"] == 0.0


def test_dynamic_confusion_matrix_invalid_inputs(synthetic_predictions):
    """Verifies invalid thresholds (>1.0) or unknown model names raise a clear ValueError."""
    with pytest.raises(ValueError):
        compute_dynamic_confusion_matrix(synthetic_predictions, model_name="Model_A", threshold=1.2)

    with pytest.raises(ValueError):
        compute_dynamic_confusion_matrix(synthetic_predictions, model_name="NonExistentModel", threshold=0.5)


def test_evaluate_threshold_costs_logic_and_optimality(synthetic_predictions):
    """Verifies Bayes threshold calculation, total/per-booking costs, and that cost_optimal <= other policies."""
    cost_df = evaluate_threshold_costs(
        synthetic_predictions,
        fp_cost=250.0,
        fn_cost=100.0,
        user_threshold=0.50,
    )

    assert len(cost_df) == 6
    assert set(cost_df["policy"]) == {"default_0.50", "user_selected", "cost_optimal"}
    assert (cost_df["n_records"] == 6).all()
    assert np.allclose(cost_df["bayes_theoretical_threshold"], round(250 / 350, 4))

    # Model_A at threshold 0.50: 1 FP (250) + 1 FN (100) = 350 total cost
    row_a_default = cost_df[(cost_df["model"] == "Model_A") & (cost_df["policy"] == "default_0.50")].iloc[0]
    assert row_a_default["total_cost"] == 350.0
    assert np.isclose(row_a_default["cost_per_booking"], 350.0 / 6.0)

    # Optimal policy must never cost more than default or user threshold
    for model_name in ["Model_A", "Model_B"]:
        sub = cost_df[cost_df["model"] == model_name]
        opt_cost = sub[sub["policy"] == "cost_optimal"]["total_cost"].iloc[0]
        def_cost = sub[sub["policy"] == "default_0.50"]["total_cost"].iloc[0]
        usr_cost = sub[sub["policy"] == "user_selected"]["total_cost"].iloc[0]
        assert opt_cost <= def_cost
        assert opt_cost <= usr_cost


def test_evaluate_threshold_costs_validation(synthetic_predictions):
    """Ensures negative costs or zero total cost are rejected."""
    with pytest.raises(ValueError):
        evaluate_threshold_costs(synthetic_predictions, fp_cost=-10, fn_cost=100)

    with pytest.raises(ValueError):
        evaluate_threshold_costs(synthetic_predictions, fp_cost=0, fn_cost=0)