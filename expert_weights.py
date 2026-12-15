"""Экспертные априорные веса («веса врача») для LinUCB.

Это линейная аппроксимация ожидаемой полезности arm: чем выше
интенсивность, тем сильнее штраф за боль/стресс/вторую тренировку и
тем сильнее плюс за энергию и хороший сон. Веса синтетические —
в продукте их должен заменить согласованный с гинекологом прайор
(регуляризация λ к экспертным весам, гипотеза H3).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from policy_io import ARM_INTENSITY, ARMS, FEATURES

WEIGHTS_PATH = Path(__file__).with_name("expert_weights.csv")


def build_prior() -> dict[str, list[float]]:
    prior: dict[str, list[float]] = {}
    for arm in ARMS:
        intensity = ARM_INTENSITY[arm]
        prior[arm] = [
            0.70 - 0.55 * intensity,  # bias
            0.0,                      # cycle_day_norm
            -0.05 - 0.25 * intensity,  # phase_menstrual
            0.05 * intensity,          # phase_follicular
            0.05 + 0.15 * intensity,   # phase_ovulatory
            -0.06 * intensity,         # phase_luteal
            -(0.35 + 0.55 * intensity),  # pain_norm
            0.18,                      # mood_norm
            0.30 + 0.35 * intensity,   # energy_norm
            -0.15,                     # stress_norm
            0.15,                      # sleep_norm
            -(0.05 + 0.15 * intensity),  # delayed_norm
            -(0.09 + 0.25 * intensity),  # session_today
            -0.05,                     # days_since_session_norm
        ]
    return prior


def write_prior(path: str | Path = WEIGHTS_PATH) -> None:
    prior = build_prior()
    path = Path(path)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["arm", *FEATURES])
        for arm in ARMS:
            writer.writerow([arm, *[round(v, 6) for v in prior[arm]]])


def load_prior(path: str | Path = WEIGHTS_PATH) -> dict[str, list[float]]:
    path = Path(path)
    if not path.exists():
        write_prior(path)
    prior: dict[str, list[float]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            arm = row.pop("arm")
            if list(row.keys()) != FEATURES:
                raise ValueError(f"expert_weights.csv: неожиданные колонки {list(row)}")
            prior[arm] = [float(row[name]) for name in FEATURES]
    missing = set(ARMS) - set(prior)
    if missing:
        raise ValueError(f"expert_weights.csv: нет arm {sorted(missing)}")
    return prior


def main() -> int:
    parser = argparse.ArgumentParser(description="Экспертные веса (синтетический прайор)")
    parser.add_argument("--out", default=str(WEIGHTS_PATH))
    args = parser.parse_args()
    write_prior(args.out)
    print(f"expert weights -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
