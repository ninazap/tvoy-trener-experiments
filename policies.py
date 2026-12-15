"""Политики сравнения: правила (baseline ТЗ), ε-greedy сбор логов, оракулы.

Правила повторяют lib/recommendation.dart (R1–R8 + fallback), чтобы
стенд сравнивался с тем, что реально показывает приложение.
"""

from __future__ import annotations

import numpy as np

from policy_io import ARMS, clip
from env import allowed_by_equipment, allowed_by_rules, expected_engagement

FALLBACK_ORDER = {
    "full_body_intense": ["full_body_intense", "strength", "cardio_moderate", "light_strength_lower", "mobility", "recovery"],
    "strength": ["strength", "light_strength_lower", "cardio_moderate", "mobility", "recovery"],
    "cardio_moderate": ["cardio_moderate", "light_strength_lower", "mobility", "recovery"],
    "light_strength_lower": ["light_strength_lower", "mobility", "recovery"],
    "mobility": ["mobility", "recovery"],
    "recovery": ["recovery"],
}


def rule_arm(ctx: dict) -> str:
    """R1–R8 из ТЗ §7.3 (то же, что в recommendation.dart)."""
    checkin = bool(ctx.get("checkin_present"))
    pain = ctx.get("pain")
    mood = ctx.get("mood")
    phase = ctx.get("phase")

    if checkin and ((pain is not None and pain >= 7) or (mood is not None and mood <= 3)):
        return "recovery"
    if checkin and pain is not None and pain >= 4:
        return "light_strength_lower"
    if ctx.get("session_today"):
        return "recovery"
    if not checkin:
        return {
            "menstrual": "mobility",
            "follicular": "strength",
            "ovulatory": "full_body_intense",
        }.get(phase, "cardio_moderate")
    if phase == "menstrual":
        return "mobility"
    if phase == "ovulatory" and (pain or 0) <= 2 and (mood if mood is not None else 5) >= 7:
        return "full_body_intense"
    if phase == "follicular" and (pain or 0) <= 3:
        return "strength"
    if phase == "luteal" and (pain or 0) <= 3:
        return "cardio_moderate"
    return "light_strength_lower"


def _fit_to_allowed(arm: str, allowed: list[str]) -> str:
    for candidate in FALLBACK_ORDER[arm]:
        if candidate in allowed:
            return candidate
    return allowed[0]


class RulesPolicy:
    """Детерминированные правила ТЗ; safety-маска применяется как в приложении."""

    name = "rules"

    def __init__(self, rules: list[dict]):
        self.rules = rules

    def allowed(self, ctx: dict) -> list[str]:
        return allowed_by_rules(ctx, self.rules)

    def choose(self, ctx: dict, profile: dict | None = None) -> str:
        allowed = self.allowed(ctx)
        return _fit_to_allowed(rule_arm(ctx), allowed)


class EpsilonGreedyRules(RulesPolicy):
    """ε-greedy поверх правил: так собираются логи с propensities.

    Данные для обучения обязаны содержать рандомизацию, иначе
    off-policy оценка чужой политики по ним невозможна.
    """

    name = "behavior_epsilon_greedy"

    def __init__(self, rules: list[dict], epsilon: float = 0.20, seed: int = 7):
        super().__init__(rules)
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def choose_with_propensity(self, ctx: dict) -> tuple[str, float]:
        allowed = self.allowed(ctx)
        base = _fit_to_allowed(rule_arm(ctx), allowed)
        if base not in allowed:  # защита от рассинхронизации правил
            arm = allowed[int(self.rng.integers(len(allowed)))]
            return arm, 1.0 / len(allowed)
        if self.rng.random() < self.epsilon:
            arm = allowed[int(self.rng.integers(len(allowed)))]
            propensity = self.epsilon / len(allowed)
            if arm == base:
                propensity += 1.0 - self.epsilon
            return arm, propensity
        return base, 1.0 - self.epsilon + self.epsilon / len(allowed)


def oracle_safe_choose(ctx: dict, profile: dict, rules: list[dict]) -> str:
    """Верхняя граница безопасных политик: знает истину, но соблюдает маску."""
    allowed = allowed_by_rules(ctx, rules)
    return max(allowed, key=lambda arm: expected_engagement(ctx, profile, arm))


def oracle_unconstrained_choose(ctx: dict, profile: dict) -> str:
    """Верхняя граница без маски (небезопасная, только для метрики потерь)."""
    allowed = allowed_by_equipment(ctx)
    return max(allowed, key=lambda arm: expected_engagement(ctx, profile, arm))


def clip_propensity(propensity: float) -> float:
    return clip(propensity, 1e-6, 1.0)
