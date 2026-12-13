from src.application.promotion import PromotionPolicy, evaluate_promotion


def metrics(accuracy=0.97, f1=0.97, recalls=(0.95, 0.96, 0.97)):
    names = ["setosa", "versicolor", "virginica"]
    return {
        "accuracy": accuracy,
        "f1_weighted": f1,
        "classification_report": {
            name: {"recall": r} for name, r in zip(names, recalls)
        },
    }


def test_good_candidate_approved():
    decision = evaluate_promotion(metrics(), champion=metrics(0.96, 0.96))
    assert decision.approved


def test_below_floor_rejected():
    assert not evaluate_promotion(metrics(accuracy=0.85)).approved


def test_class_recall_floor_catches_silent_class_loss():
    decision = evaluate_promotion(metrics(recalls=(0.99, 0.99, 0.40)))
    assert not decision.approved
    assert any("virginica" in r for r in decision.reasons)


def test_regression_against_champion_rejected():
    decision = evaluate_promotion(
        metrics(accuracy=0.94, f1=0.94), champion=metrics(0.99, 0.99)
    )
    assert not decision.approved


def test_drift_blocks_promotion():
    assert not evaluate_promotion(metrics(), drifted=True).approved
    relaxed = PromotionPolicy(require_no_drift=False)
    assert evaluate_promotion(metrics(), drifted=True, policy=relaxed).approved


def test_first_model_has_no_champion_to_regress_against():
    assert evaluate_promotion(metrics(), champion=None).approved
