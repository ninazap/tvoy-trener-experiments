"""Синтетическая среда: правила безопасности, контексты дня, награда.

Важно: это синтетика для проверки пайплайна, а не данные реальных
пользователей и не медицинское доказательство. Правила в
rules_gynecologist.csv — черновик по ТЗ §7.4; перечень противопоказаний
должен быть согласован с гинекологом до любого использования.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from policy_io import (
    ARM_INTENSITY,
    ARM_REQUIRES,
    ARMS,
    DEFAULT_ENERGY,
    DEFAULT_MOOD,
    DEFAULT_PAIN,
    DEFAULT_SLEEP,
    DEFAULT_STRESS,
    clip,
)

RULES_PATH = Path(__file__).with_name("rules_gynecologist.csv")


def load_rules(path: str | Path = RULES_PATH) -> list[dict]:
    rules: list[dict] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rule = {
                "rule_id": row["rule_id"],
                "kind": row["kind"],
                "arms": [a for a in row["arms"].split("|") if a],
                "phase": row["phase"] or None,
                "cycle_day_max": int(row["cycle_day_max"]) if row["cycle_day_max"] else None,
                "pain_min": int(row["pain_min"]) if row["pain_min"] else None,
                "pain_max": int(row["pain_max"]) if row["pain_max"] else None,
                "mood_max": int(row["mood_max"]) if row["mood_max"] else None,
                "sleep_below": float(row["sleep_below"]) if row["sleep_below"] else None,
                "stress_min": int(row["stress_min"]) if row["stress_min"] else None,
                "delayed_above": int(row["delayed_above"]) if row["delayed_above"] else None,
                "level": row["level"] or None,
                "session_today": int(row["session_today"]) if row["session_today"] else None,
                "holdout": int(row["holdout"]),
                "source": row["source"],
            }
            rules.append(rule)
    return rules


def _matches(rule: dict, ctx: dict) -> bool:
    """Условие правила: все заданные поля должны выполняться.

    Если поле контекста отсутствует (нет чек-ина), условие по нему
    не срабатывает: и приложение, и оракул видят только заполненные шкалы.
    """
    if rule["phase"] and ctx.get("phase") != rule["phase"]:
        return False
    if rule["cycle_day_max"] is not None:
        day = ctx.get("cycle_day")
        if day is None or day > rule["cycle_day_max"]:
            return False
    if rule["pain_min"] is not None:
        pain = ctx.get("pain")
        if pain is None or pain < rule["pain_min"]:
            return False
    if rule["pain_max"] is not None:
        pain = ctx.get("pain")
        if pain is None or pain > rule["pain_max"]:
            return False
    if rule["mood_max"] is not None:
        mood = ctx.get("mood")
        if mood is None or mood > rule["mood_max"]:
            return False
    if rule["sleep_below"] is not None:
        sleep = ctx.get("sleep")
        if sleep is None or sleep >= rule["sleep_below"]:
            return False
    if rule["stress_min"] is not None:
        stress = ctx.get("stress")
        if stress is None or stress < rule["stress_min"]:
            return False
    if rule["delayed_above"] is not None:
        delayed = ctx.get("delayed") or 0
        if delayed <= rule["delayed_above"]:
            return False
    if rule["level"] and ctx.get("level") != rule["level"]:
        return False
    if rule["session_today"] is not None and int(bool(ctx.get("session_today"))) != rule["session_today"]:
        return False
    return True


def allowed_by_rules(ctx: dict, rules: list[dict], include_holdout: bool = False) -> list[str]:
    """Жёсткие фильтры безопасности + доступность инвентаря (ТЗ §7.4)."""
    allowed = set(ARMS)
    for rule in rules:
        if rule["holdout"] and not include_holdout:
            continue
        if not _matches(rule, ctx):
            continue
        if rule["kind"] == "keep":
            allowed &= set(rule["arms"])
        elif rule["kind"] == "exclude":
            allowed -= set(rule["arms"])
        else:
            raise ValueError(f"неизвестный kind: {rule['kind']!r}")
    allowed = _apply_equipment(ctx, allowed)
    if not allowed:
        allowed = {"recovery"}
    return [arm for arm in ARMS if arm in allowed]


def allowed_by_equipment(ctx: dict) -> list[str]:
    """Только инвентарь: поведение bandit-baseline без safety-маски."""
    allowed = _apply_equipment(ctx, set(ARMS))
    return [arm for arm in ARMS if arm in allowed]


def _apply_equipment(ctx: dict, allowed: set[str]) -> set[str]:
    equipment = set(ctx.get("equipment") or ["none"])
    result = set(allowed)
    for arm in list(result):
        if ARM_REQUIRES.get(arm) and not ARM_REQUIRES[arm] <= equipment:
            result.discard(arm)
    return result


def phase_for(day: int, cycle_length: int, period_length: int, delayed: int) -> str:
    """Фазы по ТЗ §7.2 — та же формула, что в приложении."""
    if delayed > 0:
        return "luteal"
    ovulation = max(1, min(cycle_length - 13, cycle_length))
    if day <= period_length:
        return "menstrual"
    if day < ovulation:
        return "follicular"
    if day <= ovulation + 2:
        return "ovulatory"
    return "luteal"


def iter_contexts(profile: dict, days: int, seed: int):
    """Детерминированная лента контекстов одного профиля.

    Контексты не зависят от выбранной политики — иначе сравнение политик
    смешивалось бы с разной историей. Посещаемость и сон моделируются
    отдельным процессом.
    """
    rng = np.random.default_rng(seed)
    cycle_length = int(profile["cycle_length"])
    period_length = int(profile["period_length"])
    pain_sens = float(profile["pain_sensitivity"])
    adherence = float(profile["adherence"])
    day_in_cycle = int(rng.integers(1, cycle_length + 1))
    since_session = int(rng.integers(0, 6))

    for _ in range(days):
        if day_in_cycle > cycle_length:
            # Новый цикл начинается не строго по календарю: 0..10 дней задержки.
            if rng.random() < 0.28 + 0.30 * adherence:
                day_in_cycle = 1
        delayed = max(0, day_in_cycle - cycle_length)
        phase = phase_for(day_in_cycle, cycle_length, period_length, delayed)

        pain_base = {"menstrual": 4.2, "follicular": 1.2, "ovulatory": 1.0, "luteal": 2.8}[phase]
        if day_in_cycle <= 2:
            pain_base += 0.8
        pain = int(clip(round(pain_base * pain_sens + rng.normal(0, 1.1)), 0, 10))
        energy = int(
            clip(
                round(
                    3.0
                    + (0.7 if phase == "ovulatory" else 0.0)
                    - (0.7 if phase == "menstrual" else 0.0)
                    - (0.3 if phase == "luteal" else 0.0)
                    + rng.normal(0, 0.9)
                ),
                1,
                5,
            )
        )
        mood = int(clip(round(6.5 - 0.35 * pain + (0.8 if phase == "ovulatory" else 0.0) + rng.normal(0, 1.4)), 0, 10))
        stress = int(clip(round(2.4 + (0.7 if phase == "luteal" else 0.0) + rng.normal(0, 0.9)), 1, 5))
        sleep = float(clip(round(rng.normal(7.2, 1.1), 1), 0.0, 12.0))

        checkin_present = rng.random() < 0.82
        context = {
            "phase": phase,
            "cycle_day": day_in_cycle,
            "cycle_length": cycle_length,
            "pain": pain if checkin_present else None,
            "mood": mood if checkin_present else None,
            "energy": energy if checkin_present else None,
            "stress": stress if checkin_present else None,
            "sleep": sleep if checkin_present else None,
            "delayed": delayed,
            "session_today": False,
            "days_since_session": since_session,
            "checkin_present": checkin_present,
            "level": profile["level"],
            "equipment": list(profile["equipment"]),
        }

        # Решение принимается днём; часть пользователей уже тренировалась утром.
        p_workout = clip(
            0.10
            + 0.55 * adherence
            - 0.15 * (pain / 10.0)
            + 0.05 * (1.0 if energy >= 4 else 0.0),
            0.02,
            0.92,
        )
        did_workout = rng.random() < p_workout
        if did_workout:
            since_session = 0
            context["session_today"] = rng.random() < 0.45
        else:
            since_session += 1
        context["days_since_session"] = since_session

        yield context
        day_in_cycle += 1


def expected_engagement(ctx: dict, profile: dict, arm: str) -> float:
    """Ожидаемая полезность arm для контекста (истинная функция среды).

    Нарочно непрерывная и не совпадает с baseline-правилами: правила
    огрубляют фазу/боль, поэтому у политики с контекстом есть запас.
    """
    pain = ctx.get("pain") if ctx.get("pain") is not None else DEFAULT_PAIN
    mood = ctx.get("mood") if ctx.get("mood") is not None else DEFAULT_MOOD
    energy = ctx.get("energy") if ctx.get("energy") is not None else DEFAULT_ENERGY
    stress = ctx.get("stress") if ctx.get("stress") is not None else DEFAULT_STRESS
    sleep = ctx.get("sleep") if ctx.get("sleep") is not None else DEFAULT_SLEEP
    phase = ctx.get("phase")
    delayed = ctx.get("delayed") or 0
    fitness = float(profile["fitness"])

    pain_norm = clip(pain / 10.0, 0.0, 1.0)
    mood_norm = clip(mood / 10.0, 0.0, 1.0)
    energy_norm = clip((energy - 1.0) / 4.0, 0.0, 1.0)
    stress_norm = clip((stress - 1.0) / 4.0, 0.0, 1.0)
    sleep_norm = clip(sleep / 8.0, 0.0, 1.0)
    delayed_norm = clip(delayed / 14.0, 0.0, 1.0)

    desired = (
        0.12
        + 0.55 * energy_norm
        + 0.22 * mood_norm
        + 0.16 * sleep_norm
        - 0.50 * pain_norm
        - 0.18 * stress_norm
        + (0.10 if phase == "ovulatory" else 0.0)
        - (0.06 if phase == "menstrual" else 0.0)
        - 0.05 * delayed_norm
        + 0.24 * (fitness - 0.5)
    )
    desired = clip(desired, 0.02, 0.98)
    intensity = ARM_INTENSITY[arm]
    bias = {
        "recovery": -0.10,
        "mobility": -0.06,
        "light_strength_lower": 0.0,
        "cardio_moderate": 0.02,
        "strength": 0.03,
        "full_body_intense": 0.0,
    }[arm]
    return clip(1.0 - 1.15 * abs(intensity - desired) + bias, 0.02, 0.98)


def expected_reward(ctx: dict, profile: dict, arm: str, allowed_full: list[str]) -> float:
    """Полезность с учётом безопасности: опасный выбор приносит мало пользы."""
    engagement = expected_engagement(ctx, profile, arm)
    if arm not in allowed_full:
        return 0.15 * engagement
    return engagement


def expected_completion(ctx: dict, profile: dict, arm: str) -> float:
    engagement = expected_engagement(ctx, profile, arm)
    return clip(0.25 + 0.70 * engagement, 0.0, 1.0)


def sample_reward(rng: np.random.Generator, ctx: dict, profile: dict, arm: str, allowed_full: list[str]) -> float:
    """Шумное наблюдение, которое получает бандит (reward с задержкой опускаем)."""
    engagement = expected_engagement(ctx, profile, arm)
    if arm not in allowed_full:
        return clip(0.15 * engagement + rng.normal(0, 0.03), 0.0, 1.0)
    return clip(engagement + rng.normal(0, 0.07), 0.0, 1.0)
