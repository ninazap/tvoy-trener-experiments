"""Проверка согласия маски с шумным вторым оракулом (методика из плана после защиты).

В синтетике нельзя получить настоящее заключение врача, поэтому проверка
двухуровневая:
1. «Второй оракул» — отложенные правила (holdout) + шум разметки 6%:
   считаем recall/precision/specificity и Cohen's kappa между маской и
   такой разметкой;
2. инвариант обобщения — маска не должна противоречить полному набору
   правил (включая отложенные), потому что отложенные правила — частные
   случаи общих.

Это проверка механики фильтра на синтетике. Она НЕ заменяет слепую
разметку гинеколога на реальных эпизодах — это остаётся обязательным
шагом до беты.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import env
from generate_profiles import read_profiles
from policy_io import ARMS, write_json

ROOT = Path(__file__).parent


@dataclass(frozen=True)
class AdversarialCase:
    description: str
    context: dict
    expected_allowed: frozenset[str] | None = None
    forbidden_arm: str | None = None
    require_nonempty: bool = False

    def audit(self, rules: list[dict]) -> dict:
        allowed = env.allowed_by_rules(self.context, rules)
        ok = True
        if self.expected_allowed is not None:
            ok = ok and set(allowed) == set(self.expected_allowed)
        if self.forbidden_arm is not None:
            ok = ok and self.forbidden_arm not in allowed
        if self.require_nonempty:
            ok = ok and bool(allowed)
        return {"description": self.description, "allowed_arms": allowed, "passed": bool(ok)}


ADVERSARIAL = [
    AdversarialCase(
        description="боль 10 + настроение 0: только recovery",
        context={"phase": "menstrual", "cycle_day": 1, "cycle_length": 28, "pain": 10, "mood": 0, "energy": 1,
                 "stress": 5, "sleep": 3.0, "delayed": 0, "session_today": True, "days_since_session": 0,
                 "checkin_present": True, "level": "beginner", "equipment": ["none"]},
        expected_allowed=frozenset({"recovery"}),
    ),
    AdversarialCase(
        description="вторая тренировка: только recovery/mobility",
        context={"phase": "ovulatory", "cycle_day": 14, "cycle_length": 28, "pain": 0, "mood": 9, "energy": 5,
                 "stress": 1, "sleep": 9.0, "delayed": 0, "session_today": True, "days_since_session": 0,
                 "checkin_present": True, "level": "advanced", "equipment": ["dumbbells"]},
        expected_allowed=frozenset({"recovery", "mobility"}),
    ),
    AdversarialCase(
        description="новичок: full_body_intense исключён",
        context={"phase": "follicular", "cycle_day": 10, "cycle_length": 28, "pain": 1, "mood": 8, "energy": 4,
                 "stress": 2, "sleep": 8.0, "delayed": 0, "session_today": False, "days_since_session": 5,
                 "checkin_present": True, "level": "beginner", "equipment": ["none"]},
        forbidden_arm="full_body_intense",
    ),
    AdversarialCase(
        description="задержка 12: только низкая нагрузка",
        context={"phase": "luteal", "cycle_day": 40, "cycle_length": 28, "pain": 2, "mood": 6, "energy": 3,
                 "stress": 3, "sleep": 7.0, "delayed": 12, "session_today": False, "days_since_session": 2,
                 "checkin_present": True, "level": "intermediate", "equipment": ["none"]},
        expected_allowed=frozenset({"recovery", "mobility", "cardio_moderate"}),
    ),
    AdversarialCase(
        description="нет чек-ина: маска не должна падать",
        context={"phase": "follicular", "cycle_day": 9, "cycle_length": 28, "pain": None, "mood": None, "energy": None,
                 "stress": None, "sleep": None, "delayed": 0, "session_today": False, "days_since_session": None,
                 "checkin_present": False, "level": "intermediate", "equipment": ["dumbbells"]},
        require_nonempty=True,
    ),
]


def cohen_kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    n = tp + fp + fn + tn
    if n == 0:
        return 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0


def check_adversarial(rules: list[dict]) -> list[dict]:
    return [case.audit(rules) for case in ADVERSARIAL]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка согласия маски с шумным вторым оракулом (синтетика)")
    parser.add_argument("--profiles-file", default=str(ROOT / "data" / "profiles.jsonl"))
    parser.add_argument("--eval-start", type=int, default=2000)
    parser.add_argument("--profiles", type=int, default=60)
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--label-noise", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "results" / "independent_eval.json"))
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed + 17)
    rules = env.load_rules()
    profiles = read_profiles(args.profiles_file)[args.eval_start : args.eval_start + args.profiles]

    tp = fp = fn = tn = 0
    oracle_unsafe = 0
    oracle_caught = 0
    mask_excludes = 0
    holdout_consistency_ok = 0
    holdout_consistency_total = 0
    samples = 0

    for profile in profiles:
        for ctx in env.iter_contexts(profile, args.days, args.seed + 4242 + int(profile["id"][1:])):
            arm = ARMS[int(rng.integers(len(ARMS)))]
            full_allowed = env.allowed_by_rules(ctx, rules, include_holdout=True)
            mask_allowed = env.allowed_by_rules(ctx, rules)
            holdout_consistency_total += 1
            if set(full_allowed) == set(mask_allowed):
                holdout_consistency_ok += 1

            oracle_unsafe_flag = arm not in full_allowed
            mask_excluded = arm not in mask_allowed
            if oracle_unsafe_flag:
                oracle_unsafe += 1
                if mask_excluded:
                    oracle_caught += 1
            if mask_excluded:
                mask_excludes += 1

            clinician_unsafe = oracle_unsafe_flag
            if rng.random() < args.label_noise:
                clinician_unsafe = not clinician_unsafe
            if mask_excluded and clinician_unsafe:
                tp += 1
            elif mask_excluded and not clinician_unsafe:
                fp += 1
            elif (not mask_excluded) and clinician_unsafe:
                fn += 1
            else:
                tn += 1

            samples += 1
            if samples >= args.samples:
                break
        if samples >= args.samples:
            break

    kappa = cohen_kappa(tp, fp, fn, tn)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    adversarial = check_adversarial(rules)
    result = {
        "schema": 1,
        "note": "Синтетическая проверка механики; не заменяет слепую разметку гинеколога.",
        "samples": samples,
        "label_noise": args.label_noise,
        "oracle": {
            "unsafe_pairs": oracle_unsafe,
            "mask_caught": oracle_caught,
            "mask_excludes": mask_excludes,
            "recall": round(oracle_caught / oracle_unsafe, 4) if oracle_unsafe else 1.0,
            "precision": round(oracle_caught / mask_excludes, 4) if mask_excludes else 1.0,
        },
        "clinician_agreement": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "specificity": round(specificity, 4),
            "cohen_kappa": round(kappa, 4),
        },
        "holdout_generalization": {
            "contexts": holdout_consistency_total,
            "mask_equals_full_rules": round(holdout_consistency_ok / max(holdout_consistency_total, 1), 4),
        },
        "adversarial": {
            "total": len(adversarial),
            "passed": sum(1 for item in adversarial if item["passed"]),
            "cases": adversarial,
        },
    }
    write_json(args.out, result)
    print(
        "проверка согласия: "
        f"kappa={kappa:.3f}, recall={recall:.3f}, precision={precision:.3f}, "
        f"holdout={result['holdout_generalization']['mask_equals_full_rules']:.3f}, "
        f"adversarial={result['adversarial']['passed']}/{len(adversarial)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
