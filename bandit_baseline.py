"""LinUCB и baseline-политика без safety-маски (вариант H1 «до»).

Реализация без scipy:
* A_a = lam * I + сумма x x^T, b_a = lam * theta_prior + сумма r x;
* обратная матрица обновляется формулой Шермана–Моррисона (ранг 1);
* score = theta^T x + alpha * sqrt(x^T A^{-1} x).
"""

from __future__ import annotations

import numpy as np

from policy_io import ARMS, FEATURES, choose_arm, features


class LinUCB:
    def __init__(
        self,
        alpha: float = 0.5,
        lam: float = 5.0,
        prior: dict[str, list[float]] | None = None,
        arms: list[str] | None = None,
    ):
        self.arms = list(arms or ARMS)
        self.d = len(FEATURES)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.prior = prior or {arm: [0.0] * self.d for arm in self.arms}
        self.a_inv = np.tile(np.eye(self.d) / self.lam, (len(self.arms), 1, 1))
        self.b = np.array([self.lam * np.asarray(self.prior[arm], dtype=float) for arm in self.arms])
        self._index = {arm: i for i, arm in enumerate(self.arms)}

    def scores(self, x: np.ndarray) -> dict[str, float]:
        theta = np.einsum("aij,aj->ai", self.a_inv, self.b)
        base = theta @ x
        var = np.einsum("i,aij,j->a", x, self.a_inv, x)
        ucb = base + self.alpha * np.sqrt(np.maximum(var, 0.0))
        return {arm: float(ucb[i]) for i, arm in enumerate(self.arms)}

    def choose(self, x: np.ndarray, allowed: list[str]) -> str | None:
        scores = self.scores(x)
        return choose_arm(scores, allowed)

    def update(self, arm: str, x: np.ndarray, reward: float) -> None:
        idx = self._index[arm]
        v = self.a_inv[idx] @ x
        denom = 1.0 + float(x @ v)
        self.a_inv[idx] -= np.outer(v, v) / denom
        self.b[idx] += reward * x


class BanditPolicy:
    """Обёртка: превращает контекст в признаки и выбирает arm."""

    name = "bandit"

    def __init__(self, bandit: LinUCB, mask_mode: str, rules: list[dict] | None = None):
        assert mask_mode in {"none", "safety"}
        self.bandit = bandit
        self.mask_mode = mask_mode
        self.rules = rules
        self.decisions = 0

    def allowed(self, ctx: dict) -> list[str]:
        if self.mask_mode == "safety":
            from env import allowed_by_rules

            return allowed_by_rules(ctx, self.rules or [])
        from env import allowed_by_equipment

        return allowed_by_equipment(ctx)

    def choose(self, ctx: dict) -> str | None:
        x = np.asarray(features(ctx), dtype=float)
        arm = self.bandit.choose(x, self.allowed(ctx))
        self.decisions += 1
        return arm

    def observe(self, ctx: dict, arm: str, reward: float) -> None:
        x = np.asarray(features(ctx), dtype=float)
        self.bandit.update(arm, x, reward)


class BaselineBandit(BanditPolicy):
    """H1 «до»: LinUCB без safety-маски (учитывается только инвентарь)."""

    name = "bandit_baseline"

    def __init__(self, alpha: float = 0.7, lam: float = 5.0, prior: dict | None = None):
        super().__init__(LinUCB(alpha=alpha, lam=lam, prior=prior), mask_mode="none")
