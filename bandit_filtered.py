"""LinUCB с safety-маской до выбора (вариант H1 «после»).

Отличие от baseline:
1. safety-маска F1–F8 применяется ДО argmax, поэтому недопустимый arm
   не может быть выбран ни при исследовании, ни при эксплуатации;
2. регуляризация к экспертным весам (λ * theta_prior в b);
3. отдельный ablation-класс MaskedBandit — та же маска без прайора,
   чтобы отделить эффект маски от эффекта прайора.
"""

from __future__ import annotations

from bandit_baseline import BanditPolicy, LinUCB


class FilteredBandit(BanditPolicy):
    """Маска + экспертный прайор: основной вариант политики."""

    name = "bandit_filtered"

    def __init__(self, rules: list[dict], alpha: float = 0.45, lam: float = 5.0, prior: dict | None = None):
        super().__init__(LinUCB(alpha=alpha, lam=lam, prior=prior), mask_mode="safety", rules=rules)


class MaskedBandit(BanditPolicy):
    """Ablation: маска без экспертного прайора."""

    name = "bandit_masked"

    def __init__(self, rules: list[dict], alpha: float = 0.55, lam: float = 5.0):
        super().__init__(LinUCB(alpha=alpha, lam=lam, prior=None), mask_mode="safety", rules=rules)
