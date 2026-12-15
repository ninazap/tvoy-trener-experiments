"""Генератор синтетических профилей (ТЗ §15.2: когортные признаки).

10 000 профилей с фиксированным seed — данные среды, а не данные беты.
В отчёт и на защиту они идут только как синтетический стенд.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from policy_io import clip


def generate_profiles(n: int = 10_000, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    profiles = []
    for idx in range(n):
        level = str(rng.choice(["beginner", "intermediate", "advanced"], p=[0.34, 0.44, 0.22]))
        fitness_mean = {"beginner": 0.30, "intermediate": 0.55, "advanced": 0.78}[level]
        fitness = clip(rng.normal(fitness_mean, 0.09), 0.05, 0.98)
        cycle_length = int(np.clip(round(rng.normal(28, 3.5)), 21, 45))
        period_length = int(np.clip(round(rng.normal(5, 1.3)), 2, 8))
        pain_sensitivity = clip(rng.normal(1.0, 0.22), 0.5, 1.8)
        adherence = clip(rng.normal(0.55, 0.20), 0.10, 0.95)
        equipment = ["dumbbells"] if rng.random() < 0.45 else ["none"]
        profiles.append(
            {
                "id": f"p{idx:05d}",
                "level": level,
                "age_band": str(rng.choice(["18-24", "25-34", "35-45", "46+"], p=[0.18, 0.42, 0.30, 0.10])),
                "fitness": round(float(fitness), 4),
                "pain_sensitivity": round(float(pain_sensitivity), 4),
                "adherence": round(float(adherence), 4),
                "cycle_length": cycle_length,
                "period_length": period_length,
                "equipment": equipment,
            }
        )
    return profiles


def write_profiles(path: str | Path, profiles: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for profile in profiles:
            fh.write(json.dumps(profile, ensure_ascii=False) + "\n")


def read_profiles(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Генератор синтетических профилей")
    parser.add_argument("--profiles", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(Path(__file__).with_name("data") / "profiles.jsonl"))
    args = parser.parse_args(argv)

    profiles = generate_profiles(args.profiles, args.seed)
    write_profiles(args.out, profiles)
    levels = {level: sum(1 for p in profiles if p["level"] == level) for level in ("beginner", "intermediate", "advanced")}
    with_dumbbells = sum(1 for p in profiles if "dumbbells" in p["equipment"])
    print(f"profiles: {len(profiles)} -> {args.out}")
    print(f"levels: {levels}")
    print(f"dumbbells: {with_dumbbells} ({with_dumbbells / len(profiles):.0%})")
    print(f"cycle_length: {min(p['cycle_length'] for p in profiles)}..{max(p['cycle_length'] for p in profiles)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
