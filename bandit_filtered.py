from __future__ import annotations
from bandit_baseline import BanditPolicy, LinUCB

class FilteredBandit(BanditPolicy):
    name = 'bandit_filtered'

    def __init__(self, rules: list[dict], alpha: float=0.45, lam: float=5.0, prior: dict | None=None):
        super().__init__(LinUCB(alpha=alpha, lam=lam, prior=prior), mask_mode='safety', rules=rules)

class MaskedBandit(BanditPolicy):
    name = 'bandit_masked'

    def __init__(self, rules: list[dict], alpha: float=0.55, lam: float=5.0):
        super().__init__(LinUCB(alpha=alpha, lam=lam, prior=None), mask_mode='safety', rules=rules)
