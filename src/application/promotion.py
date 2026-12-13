"""Model-promotion gate (application layer).

A candidate model replaces the champion only when it clears every
check, not just a headline metric:

- accuracy and weighted F1 at or above absolute floors,
- no regression against the champion beyond a small tolerance,
- every class recall at or above a floor (a model that quietly
  stops predicting one class must not ship),
- no significant data drift between the reference window the
  champion was validated on and the candidate's evaluation window.

The gate is a pure function over metric dicts, so the decision is
unit-testable and the same code runs in CI, a CLI, or a pipeline.
Promotion itself (moving the registry alias) goes through the
tracking port.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PromotionPolicy:
    min_accuracy: float = 0.90
    min_f1_weighted: float = 0.90
    min_class_recall: float = 0.80
    max_regression: float = 0.01  # allowed drop vs champion
    require_no_drift: bool = True


@dataclass
class PromotionDecision:
    approved: bool
    reasons: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        verdict = "APPROVED" if self.approved else "REJECTED"
        lines = [f"promotion {verdict}"]
        lines += [f"  - {reason}" for reason in self.reasons]
        return "\n".join(lines)


def _class_recalls(metrics: dict) -> dict[str, float]:
    report = metrics.get("classification_report", {})
    return {
        name: values["recall"]
        for name, values in report.items()
        if isinstance(values, dict) and "recall" in values
        and name not in {"accuracy", "macro avg", "weighted avg"}
    }


def evaluate_promotion(
    candidate: dict,
    champion: dict | None = None,
    drifted: bool = False,
    policy: PromotionPolicy | None = None,
) -> PromotionDecision:
    """Decide whether ``candidate`` may replace ``champion``."""
    policy = policy or PromotionPolicy()
    reasons: list[str] = []
    approved = True

    def check(ok: bool, message: str) -> None:
        nonlocal approved
        reasons.append(("pass: " if ok else "fail: ") + message)
        approved = approved and ok

    check(
        candidate["accuracy"] >= policy.min_accuracy,
        f"accuracy {candidate['accuracy']:.3f} >= {policy.min_accuracy}",
    )
    check(
        candidate["f1_weighted"] >= policy.min_f1_weighted,
        f"f1_weighted {candidate['f1_weighted']:.3f} >= {policy.min_f1_weighted}",
    )
    for name, recall in sorted(_class_recalls(candidate).items()):
        check(
            recall >= policy.min_class_recall,
            f"recall[{name}] {recall:.3f} >= {policy.min_class_recall}",
        )
    if champion is not None:
        for metric in ("accuracy", "f1_weighted"):
            drop = champion[metric] - candidate[metric]
            check(
                drop <= policy.max_regression,
                f"{metric} regression {drop:+.3f} within {policy.max_regression}",
            )
    if policy.require_no_drift:
        check(not drifted, "no significant data drift in evaluation window")

    return PromotionDecision(approved=approved, reasons=reasons)
