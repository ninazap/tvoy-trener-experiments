"""Приём лога решений из приложения → записи для офлайн-обучения.

Здесь замыкается end-to-end контур: приложение (Dart) пишет лог в том
же формате, что и синтетический сборщик, а этот скрипт проверяет схему,
считает продуктовую награду по исходу сессии и готовит датасет.

Формат приложения (schema 1): на каждое решение — контекст, allowed_arms,
chosen_arm, скоры, версии, propensity, session и outcome. Если outcome
финальный (`final: true`), награда берётся из него: приложение считает её
с учётом самочувствия следующего дня. Для старых логов без outcome
работает прежняя формула:
  reward = 0.55 * доля выполненных упражнений
         + 0.25 * (тренировка завершена)
         + 0.20 * попадание RPE в целевой диапазон arm
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from policy_io import ARMS, write_json

ROOT = Path(__file__).parent

TARGET_RPE = {
    "recovery": 4,
    "mobility": 4,
    "light_strength_lower": 5,
    "cardio_moderate": 5,
    "strength": 6,
    "full_body_intense": 7,
}


def reward_from_session(entry: dict) -> float | None:
    session = entry.get("session")
    if not session:
        return None
    total = int(session.get("total_exercises") or 0)
    completed_exercises = int(session.get("completed_exercises") or 0)
    ratio = completed_exercises / total if total > 0 else 0.0
    done = 1.0 if session.get("completed") else 0.0
    rpe = float(session.get("rpe") or 0)
    target = TARGET_RPE.get(entry.get("chosen_arm", ""), 5)
    rpe_fit = max(0.0, 1.0 - abs(rpe - target) / 9.0)
    reward = 0.55 * ratio + 0.25 * done + 0.20 * rpe_fit
    return round(min(1.0, max(0.0, reward)), 6)


def reward_from_entry(entry: dict) -> float | None:
    """Приоритет — финальная награда, посчитанная в приложении.

    Приложение считает награду с учётом самочувствия следующего дня и
    помечает её `outcome.final = true`. Если такого поля нет (старый лог
    или исход ещё не финальный), используем прежнюю формулу по сессии.
    """
    outcome = entry.get("outcome")
    if isinstance(outcome, dict) and outcome.get("final") is True:
        reward = outcome.get("reward")
        if isinstance(reward, (int, float)):
            return round(float(reward), 6)
    return reward_from_session(entry)


def validate(export: dict) -> tuple[list[dict], list[str]]:
    errors: list[str] = []
    if export.get("schema") != 1:
        errors.append("ожидается schema = 1")
    decisions = export.get("decisions")
    if not isinstance(decisions, list):
        errors.append("нет списка decisions")
        return [], errors

    valid: list[dict] = []
    for index, entry in enumerate(decisions):
        prefix = f"decisions[{index}]"
        context = entry.get("context")
        if not isinstance(context, dict):
            errors.append(f"{prefix}: нет context")
            continue
        for key in ("phase", "cycle_day", "cycle_length"):
            if key not in context:
                errors.append(f"{prefix}: нет context.{key}")
        if entry.get("chosen_arm") not in ARMS:
            errors.append(f"{prefix}: неизвестный chosen_arm")
        allowed = entry.get("allowed_arms")
        if not isinstance(allowed, list):
            errors.append(f"{prefix}: нет allowed_arms")
        elif entry.get("chosen_arm") not in allowed:
            errors.append(f"{prefix}: chosen_arm не входит в allowed_arms")
        outcome = entry.get("outcome")
        if outcome is not None:
            if not isinstance(outcome, dict):
                errors.append(f"{prefix}: outcome должен быть объектом")
            elif outcome.get("final") is True and not isinstance(outcome.get("reward"), (int, float)):
                errors.append(f"{prefix}: финальный outcome без числовой reward")
        if errors:
            continue
        valid.append(
            {
                "id": entry.get("id"),
                "date": entry.get("date"),
                "context": context,
                "allowed_arms": allowed,
                "chosen_arm": entry["chosen_arm"],
                "policy_chosen_arm": entry.get("policy_chosen_arm"),
                "scores": entry.get("scores"),
                "source": entry.get("source"),
                "mode": entry.get("mode"),
                "policy_version": entry.get("policy_version"),
                "filters_version": entry.get("filters_version"),
                "propensity": float(entry.get("propensity", 1.0)),
                "session": entry.get("session"),
                "outcome": outcome,
                "reward": reward_from_entry(entry),
            }
        )
    return valid, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Импорт лога решений приложения")
    parser.add_argument("--in", dest="input", default=str(ROOT / "results" / "app_decisions.json"))
    parser.add_argument("--out", default=str(ROOT / "results" / "app_roundtrip.json"))
    args = parser.parse_args(argv)

    path = Path(args.input)
    if not path.exists():
        print(f"лог приложения не найден: {path} (шаг пропущен)")
        return 0
    export = json.loads(path.read_text(encoding="utf-8"))
    valid, errors = validate(export)
    with_reward = [entry for entry in valid if entry["reward"] is not None]
    final_outcomes = [
        entry for entry in valid if isinstance(entry.get("outcome"), dict) and entry["outcome"].get("final") is True
    ]
    followed = [entry for entry in final_outcomes if entry["outcome"].get("followed") is True]
    arm_counts = Counter(entry["chosen_arm"] for entry in valid)
    mode_counts = Counter(str(entry.get("mode")) for entry in valid)
    reward_mean = (
        round(sum(entry["reward"] for entry in with_reward) / len(with_reward), 5) if with_reward else None
    )
    summary = {
        "schema": 1,
        "source": str(path),
        "received_at": datetime.now(timezone.utc).isoformat(),
        "policy_version": export.get("policy_version"),
        "rec_mode": export.get("rec_mode"),
        "decisions": len(valid),
        "with_session_outcome": len(with_reward),
        "without_session_outcome": len(valid) - len(with_reward),
        "final_outcomes": len(final_outcomes),
        "followed_decisions": len(followed),
        "mode_counts": dict(mode_counts),
        "arm_counts": {arm: arm_counts[arm] for arm in ARMS},
        "reward_mean": reward_mean,
        "errors": errors,
        "ready_for_training": len(with_reward) >= 1 and not errors,
        "sample": valid[:3],
    }
    write_json(args.out, summary)
    print(
        f"лог приложения: {len(valid)} решений, из них с исходом {len(with_reward)}, "
        f"ошибок {len(errors)} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
