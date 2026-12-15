"""Офлайн-обучение политики по логам → артефакт §7.8 + фикстуры для Dart.

Метод: взвешенный ridge по каждому arm (bandit feedback), веса IPS
1/propensity с клипом, регуляризация к экспертным весам:
  A = lam*I + Σ w x x^T
  b = lam*theta_prior + Σ w r x
  theta = A^{-1} b;  L = chol(A^{-1});  score = theta^T x + alpha ||L^T x||.

Приложение не обучается: оно получает theta и L и только считает скоры
(ТЗ §7.9: обучение — офлайн/на сервере, клиент не обучается).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import env
from expert_weights import load_prior
from generate_profiles import read_profiles
from policy_io import (
    ARMS,
    FEATURES,
    build_artifact,
    features,
    make_fixtures,
    read_artifact,
    write_artifact,
    write_json,
)
from simulate import read_logs

ROOT = Path(__file__).parent


def fit_from_logs(
    logs: list[dict],
    prior: dict[str, list[float]],
    lam: float = 2.0,
    ips: bool = True,
) -> dict[str, dict]:
    d = len(FEATURES)
    a_mats = {arm: lam * np.eye(d) for arm in ARMS}
    b_vecs = {arm: lam * np.asarray(prior[arm], dtype=float) for arm in ARMS}
    weights = []
    for entry in logs:
        arm = entry["chosen_arm"]
        if arm not in a_mats:
            continue
        x = np.asarray(features(entry["context"]), dtype=float)
        w = 1.0
        if ips:
            propensity = max(float(entry.get("propensity", 1.0)), 1e-6)
            w = min(1.0 / propensity, 5.0)
        weights.append(w)
        a_mats[arm] += w * np.outer(x, x)
        b_vecs[arm] += w * float(entry["reward"]) * x

    params = {}
    for arm in ARMS:
        theta = np.linalg.solve(a_mats[arm], b_vecs[arm])
        a_inv = np.linalg.inv(a_mats[arm])
        a_inv = (a_inv + a_inv.T) / 2.0
        chol = np.linalg.cholesky(a_inv)
        params[arm] = {"theta": theta.tolist(), "l": chol.tolist()}
    print(f"обучение: {len(logs)} логов, средний IPS-вес {np.mean(weights):.3f}")
    return params


def build_fixture_contexts(profiles: list[dict], days: int, n_profiles: int = 8) -> list[dict]:
    """Фикстуры: реальные контексты синтетических профилей + краевые случаи."""
    contexts: list[dict] = []
    for profile in profiles[:n_profiles]:
        for index, ctx in enumerate(env.iter_contexts(profile, days, 424242 + int(profile["id"][1:]))):
            if index % 5 == 0:
                contexts.append(ctx)
    contexts.extend(
        [
            # сильная боль / низкое настроение
            {"phase": "luteal", "cycle_day": 24, "cycle_length": 28, "pain": 8, "mood": 4, "energy": 2,
             "stress": 4, "sleep": 6.0, "delayed": 0, "session_today": False, "days_since_session": 3,
             "checkin_present": True, "level": "intermediate", "equipment": ["dumbbells"]},
            {"phase": "follicular", "cycle_day": 8, "cycle_length": 28, "pain": 2, "mood": 2, "energy": 4,
             "stress": 2, "sleep": 8.0, "delayed": 0, "session_today": False, "days_since_session": 1,
             "checkin_present": True, "level": "advanced", "equipment": ["dumbbells"]},
            # умеренная боль
            {"phase": "menstrual", "cycle_day": 3, "cycle_length": 30, "pain": 5, "mood": 6, "energy": 3,
             "stress": 3, "sleep": 7.0, "delayed": 0, "session_today": False, "days_since_session": 2,
             "checkin_present": True, "level": "beginner", "equipment": ["none"]},
            # первые дни менструации
            {"phase": "menstrual", "cycle_day": 1, "cycle_length": 26, "pain": 3, "mood": 7, "energy": 3,
             "stress": 2, "sleep": 7.5, "delayed": 0, "session_today": False, "days_since_session": 4,
             "checkin_present": True, "level": "intermediate", "equipment": ["none"]},
            # задержка
            {"phase": "luteal", "cycle_day": 37, "cycle_length": 28, "pain": 2, "mood": 6, "energy": 3,
             "stress": 3, "sleep": 7.0, "delayed": 9, "session_today": False, "days_since_session": 2,
             "checkin_present": True, "level": "intermediate", "equipment": ["none"]},
            # вторая тренировка за день
            {"phase": "ovulatory", "cycle_day": 15, "cycle_length": 28, "pain": 0, "mood": 9, "energy": 5,
             "stress": 1, "sleep": 9.0, "delayed": 0, "session_today": True, "days_since_session": 0,
             "checkin_present": True, "level": "advanced", "equipment": ["dumbbells"]},
            # нет чек-ина
            {"phase": "ovulatory", "cycle_day": 14, "cycle_length": 28, "pain": None, "mood": None, "energy": None,
             "stress": None, "sleep": None, "delayed": 0, "session_today": False, "days_since_session": None,
             "checkin_present": False, "level": "intermediate", "equipment": ["none"]},
            # новичок
            {"phase": "follicular", "cycle_day": 10, "cycle_length": 28, "pain": 1, "mood": 8, "energy": 4,
             "stress": 2, "sleep": 8.0, "delayed": 0, "session_today": False, "days_since_session": 6,
             "checkin_present": True, "level": "beginner", "equipment": ["none"]},
        ]
    )
    return contexts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Офлайн-обучение политики по логам")
    parser.add_argument("--logs", default=str(ROOT / "logs" / "collection.jsonl.gz"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "policy.json"))
    parser.add_argument("--fixtures", default=str(ROOT / "fixtures" / "policy_fixtures.json"))
    parser.add_argument("--profiles-file", default=str(ROOT / "data" / "profiles.jsonl"))
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ips", action="store_true", help="отключить веса 1/propensity")
    parser.add_argument("--fixture-days", type=int, default=40)
    parser.add_argument("--fixture-profiles", type=int, default=8)
    args = parser.parse_args(argv)

    logs = read_logs(args.logs)
    counts = {arm: sum(1 for entry in logs if entry["chosen_arm"] == arm) for arm in ARMS}
    print(f"логи: {len(logs)}; по arm: {counts}")
    prior = load_prior()
    params = fit_from_logs(logs, prior, lam=args.lam, ips=not args.no_ips)

    meta = {
        "trained_on": "synthetic epsilon-greedy logs (stand)",
        "source": "ml-stand/train_policy.py",
        "decisions": len(logs),
        "seed": args.seed,
        "lam": args.lam,
        "ips": not args.no_ips,
        "expert_prior": "expert_weights.csv (synthetic expert prior)",
    }
    payload, checksum, file_text = build_artifact(params, alpha=args.alpha, version=1, meta=meta)
    payload["checksum"] = checksum
    write_artifact(args.out, payload, checksum, file_text)
    print(f"артефакт: {args.out} ({checksum[:20]}…)")

    # контрольная проверка: файл читается и checksum сходится
    read_artifact(args.out)

    profiles = read_profiles(args.profiles_file)
    contexts = build_fixture_contexts(
        profiles[2_000:2_000 + args.fixture_profiles], args.fixture_days, args.fixture_profiles
    )
    rules = env.load_rules()
    fixtures = make_fixtures(payload, contexts, lambda ctx: env.allowed_by_rules(ctx, rules))
    fixtures["artifact_path"] = "assets/policy.json"
    write_json(args.fixtures, fixtures)
    print(f"фикстуры: {args.fixtures} ({len(fixtures['cases'])} кейсов)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
