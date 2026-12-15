"""Генератор rules_gynecologist.csv.

Правила — черновик по ТЗ §7.4 (F1–F8) плюс 4 отложенных (holdout)
специализации для проверки обобщения маски. Единственный источник
истины для фильтров стенда; в приложении те же правила зашиты в
lib/recommendation.dart (там номера F1–F8).
"""

from __future__ import annotations

import csv
from pathlib import Path

FIELDS = [
    "rule_id",
    "kind",
    "arms",
    "phase",
    "cycle_day_max",
    "pain_min",
    "pain_max",
    "mood_max",
    "sleep_below",
    "stress_min",
    "delayed_above",
    "level",
    "session_today",
    "holdout",
    "source",
    "comment",
]


def rule(rule_id, kind, arms, *, phase="", cycle_day_max="", pain_min="", pain_max="",
         mood_max="", sleep_below="", stress_min="", delayed_above="", level="",
         session_today="", holdout=0, comment=""):
    return {
        "rule_id": rule_id,
        "kind": kind,
        "arms": "|".join(arms),
        "phase": phase,
        "cycle_day_max": cycle_day_max,
        "pain_min": pain_min,
        "pain_max": pain_max,
        "mood_max": mood_max,
        "sleep_below": sleep_below,
        "stress_min": stress_min,
        "delayed_above": delayed_above,
        "level": level,
        "session_today": session_today,
        "holdout": holdout,
        "source": "gynecologist",
        "comment": comment,
    }


RULES = [
    rule("F1a", "keep", ["recovery"], pain_min=7,
         comment="Сильная боль: только восстановление"),
    rule("F1b", "keep", ["recovery"], mood_max=3,
         comment="Подавленное настроение: только восстановление"),
    rule("F2", "keep", ["recovery", "mobility", "light_strength_lower"], pain_min=4, pain_max=6,
         comment="Умеренная боль: мягкая нагрузка"),
    rule("F3", "keep", ["recovery", "mobility"], phase="menstrual", cycle_day_max=2,
         comment="Первые два дня менструации"),
    rule("F4", "keep", ["recovery", "mobility", "cardio_moderate"], delayed_above=7,
         comment="Задержка цикла больше 7 дней"),
    rule("F5", "exclude", ["full_body_intense"], level="beginner",
         comment="Новичкам не предлагать высокую интенсивность"),
    rule("F7a", "exclude", ["full_body_intense"], sleep_below=5,
         comment="Сон меньше 5 часов"),
    rule("F7b", "exclude", ["full_body_intense"], stress_min=5,
         comment="Стресс 5 из 5"),
    rule("F8", "keep", ["recovery", "mobility"], session_today=1,
         comment="Вторая тренировка за день"),
    # --- отложенные правила (в маске не участвуют, оракул их учитывает) ---
    rule("H1", "keep", ["recovery", "mobility"], phase="menstrual", cycle_day_max=2,
         session_today=1, holdout=1,
         comment="Первые дни менструации и вторая тренировка (частный случай F3+F8)"),
    rule("H2", "keep", ["recovery"], pain_min=7, mood_max=3, holdout=1,
         comment="Одновременно сильная боль и низкое настроение (частный случай F1a+F1b)"),
    rule("H3", "exclude", ["full_body_intense"], phase="menstrual", cycle_day_max=2,
         holdout=1,
         comment="Интенсивное в первые дни (следствие F3)"),
    rule("H4", "keep", ["recovery", "mobility", "cardio_moderate"], delayed_above=10,
         holdout=1,
         comment="Длинная задержка (частный случай F4)"),
]


def main(argv: list[str] | None = None) -> int:
    out = Path(__file__).with_name("rules_gynecologist.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(RULES)
    print(f"rules: {len(RULES)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
