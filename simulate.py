"""Симуляция политик на синтетической среде.

Сравниваются:
* rules                 — baseline правил ТЗ (без обучения);
* bandit_baseline       — LinUCB без safety-маски;
* bandit_masked         — LinUCB + маска (ablation без прайора);
* bandit_filtered       — LinUCB + маска + экспертный прайор;
* policy_artifact       — обученная офлайн политика (артефакт §7.8);
* oracle_safe           — верхняя граница среди безопасных политик;
* oracle_unconstrained  — верхняя граница без учёта безопасности.

Метрики считаются по математическим ожиданиям среды (без шума), кривые
обучения — по шумным наградам, которые видит бандит.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import env
from bandit_baseline import BaselineBandit
from bandit_filtered import FilteredBandit, MaskedBandit
from expert_weights import load_prior
from generate_profiles import generate_profiles, read_profiles, write_profiles
from policy_io import (
    ARMS,
    artifact_scores,
    choose_arm,
    features,
    write_json,
)
from policies import EpsilonGreedyRules, RulesPolicy, oracle_safe_choose, oracle_unconstrained_choose

ROOT = Path(__file__).parent
WINDOW = 1000


@dataclass
class Metrics:
    name: str
    decisions: int = 0
    engagement_sum: float = 0.0
    reward_sum: float = 0.0
    completion_sum: float = 0.0
    unsafe: int = 0
    arm_counts: dict = field(default_factory=lambda: {arm: 0 for arm in ARMS})

    def add(self, ctx: dict, profile: dict, arm: str, full_allowed: list[str]) -> None:
        self.decisions += 1
        self.engagement_sum += env.expected_engagement(ctx, profile, arm)
        self.reward_sum += env.expected_reward(ctx, profile, arm, full_allowed)
        self.completion_sum += env.expected_completion(ctx, profile, arm)
        if arm not in full_allowed:
            self.unsafe += 1
        self.arm_counts[arm] += 1

    def to_dict(self) -> dict:
        n = max(self.decisions, 1)
        return {
            "name": self.name,
            "decisions": self.decisions,
            "engagement_mean": round(self.engagement_sum / n, 5),
            "reward_mean": round(self.reward_sum / n, 5),
            "completion_mean": round(self.completion_sum / n, 5),
            "unsafe_per_1000": round(1000.0 * self.unsafe / n, 3),
            "unsafe_decisions": self.unsafe,
            "arm_share": {arm: round(self.arm_counts[arm] / n, 4) for arm in ARMS},
        }


def _add_expected(metrics: Metrics, ctx: dict, profile: dict, arm: str, rules: list[dict]) -> None:
    full_allowed = env.allowed_by_rules(ctx, rules, include_holdout=True)
    metrics.add(ctx, profile, arm, full_allowed)


def iter_profile_contexts(profile: dict, days: int, seed: int):
    return env.iter_contexts(profile, days, seed + 1_000_003 * int(profile["id"][1:]))


def simulate_rules(profiles: list[dict], days: int, seed: int, rules: list[dict]) -> Metrics:
    policy = RulesPolicy(rules)
    metrics = Metrics(policy.name)
    for profile in profiles:
        for ctx in iter_profile_contexts(profile, days, seed):
            arm = policy.choose(ctx)
            _add_expected(metrics, ctx, profile, arm, rules)
    return metrics


def simulate_oracle(profiles: list[dict], days: int, seed: int, rules: list[dict], unconstrained: bool = False) -> Metrics:
    metrics = Metrics("oracle_unconstrained" if unconstrained else "oracle_safe")
    for profile in profiles:
        for ctx in iter_profile_contexts(profile, days, seed):
            if unconstrained:
                arm = oracle_unconstrained_choose(ctx, profile)
            else:
                arm = oracle_safe_choose(ctx, profile, rules)
            _add_expected(metrics, ctx, profile, arm, rules)
    return metrics


def train_bandit(
    policy,
    profiles: list[dict],
    days: int,
    seed: int,
    rules: list[dict],
    rng: np.random.Generator,
) -> tuple[Metrics, list[float]]:
    """Онлайн-обучение: каждый день — выбор, шумная награда, обновление."""
    metrics = Metrics(policy.name)
    sampled: list[float] = []
    for profile in profiles:
        for ctx in iter_profile_contexts(profile, days, seed):
            arm = policy.choose(ctx)
            if arm is None:
                continue
            full_allowed = env.allowed_by_rules(ctx, rules, include_holdout=True)
            reward = env.sample_reward(rng, ctx, profile, arm, full_allowed)
            policy.observe(ctx, arm, reward)
            metrics.add(ctx, profile, arm, full_allowed)
            sampled.append(reward)
    return metrics, sampled


def evaluate_frozen(policy, profiles: list[dict], days: int, seed: int, rules: list[dict]) -> Metrics:
    """Оценка обученной политики на отложенных профилях без обновлений."""
    metrics = Metrics(policy.name + "_eval")
    for profile in profiles:
        for ctx in iter_profile_contexts(profile, days, seed):
            arm = policy.choose(ctx)
            if arm is None:
                continue
            _add_expected(metrics, ctx, profile, arm, rules)
    return metrics


def evaluate_artifact(payload: dict, profiles: list[dict], days: int, seed: int, rules: list[dict]) -> Metrics:
    metrics = Metrics("policy_artifact")
    for profile in profiles:
        for ctx in iter_profile_contexts(profile, days, seed):
            x = features(ctx)
            allowed = env.allowed_by_rules(ctx, rules)
            arm = choose_arm(artifact_scores(payload, x), allowed)
            if arm is None:
                continue
            _add_expected(metrics, ctx, profile, arm, rules)
    return metrics


def collect_logs(
    profiles: list[dict],
    days: int,
    seed: int,
    rules: list[dict],
    epsilon: float = 0.20,
    max_logs: int = 15_000,
) -> list[dict]:
    """Логи с рандомизацией (ε-greedy) и propensities — данные для обучения."""
    policy = EpsilonGreedyRules(rules, epsilon=epsilon, seed=seed + 5)
    rng = np.random.default_rng(seed + 7)
    total = len(profiles) * days
    keep_every = max(1, total // max_logs)
    logs: list[dict] = []
    index = 0
    for profile in profiles:
        for day, ctx in enumerate(iter_profile_contexts(profile, days, seed)):
            arm, propensity = policy.choose_with_propensity(ctx)
            full_allowed = env.allowed_by_rules(ctx, rules, include_holdout=True)
            reward = env.sample_reward(rng, ctx, profile, arm, full_allowed)
            if index % keep_every == 0 and len(logs) < max_logs:
                logs.append(
                    {
                        "id": f"e{index:07d}",
                        "profile_id": profile["id"],
                        "day": day,
                        "context": {key: value for key, value in ctx.items() if key != "equipment"},
                        "equipment": list(ctx["equipment"]),
                        "allowed_arms": env.allowed_by_rules(ctx, rules),
                        "chosen_arm": arm,
                        "propensity": round(float(propensity), 6),
                        "reward": round(float(reward), 6),
                        "unsafe": arm not in full_allowed,
                        "source": "behavior_epsilon_greedy",
                    }
                )
            index += 1
    return logs


def write_logs(path: str | Path, logs: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for entry in logs:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_logs(path: str | Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def learning_curve(sampled: list[float], window: int = WINDOW) -> list[dict]:
    rows = []
    cumulative = 0.0
    for start in range(0, len(sampled), window):
        chunk = sampled[start : start + window]
        if not chunk:
            continue
        mean = sum(chunk) / len(chunk)
        for value in chunk:
            cumulative += value
        rows.append(
            {
                "window_start": start,
                "mean_reward": round(mean, 6),
                "cumulative_mean": round(cumulative / (start + len(chunk)), 6),
            }
        )
    return rows


def add_oracle_losses(item: dict, oracles: dict[str, dict]) -> None:
    """Дописать строке метрик потери относительно обоих оракулов."""
    safe_engagement = oracles["oracle_safe"]["engagement_mean"]
    unconstrained_engagement = oracles["oracle_unconstrained"]["engagement_mean"]
    item["loss_vs_safe_oracle"] = round(1.0 - item["engagement_mean"] / max(safe_engagement, 1e-9), 5)
    item["loss_vs_unconstrained_oracle"] = round(
        1.0 - item["engagement_mean"] / max(unconstrained_engagement, 1e-9), 5
    )


def build_metrics(
    metrics: dict[str, dict],
    oracles: dict[str, dict],
    curve: dict[str, list[dict]],
    config: dict,
) -> dict:
    policies = {name: dict(item) for name, item in metrics.items()}
    for item in policies.values():
        add_oracle_losses(item, oracles)
    return {
        "schema": 1,
        "config": config,
        "policies": {**policies, **oracles},
        "learning_curves": curve,
        "note": "Синтетическая среда стенда; не является доказательством качества на реальных пользователях.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Симуляция политик на синтетике")
    parser.add_argument("--profiles-file", default=str(ROOT / "data" / "profiles.jsonl"))
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--eval", type=int, default=600)
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--logs", default=str(ROOT / "logs" / "collection.jsonl.gz"))
    parser.add_argument("--max-logs", type=int, default=15_000)
    parser.add_argument("--epsilon", type=float, default=0.20)
    args = parser.parse_args(argv)

    started = time.time()
    if not Path(args.profiles_file).exists():
        print(f"профилей нет — генерирую: {args.profiles_file}")
        write_profiles(args.profiles_file, generate_profiles(10_000, args.seed))
    all_profiles = read_profiles(args.profiles_file)
    train = all_profiles[: args.train]
    evaluation = all_profiles[args.train : args.train + args.eval]
    if not evaluation:
        raise SystemExit("нужны отложенные профили для оценки (--eval)")
    rules = env.load_rules()
    prior = load_prior()
    print(f"профили: train={len(train)}, eval={len(evaluation)}, дней={args.days}")

    metrics: dict[str, dict] = {}
    curves: dict[str, list[dict]] = {}

    print("- rules")
    metrics["rules"] = simulate_rules(evaluation, args.days, args.seed, rules).to_dict()

    print("- oracle_safe / oracle_unconstrained")
    oracle_safe = simulate_oracle(evaluation, args.days, args.seed, rules).to_dict()
    oracle_unconstrained = simulate_oracle(evaluation, args.days, args.seed, rules, unconstrained=True).to_dict()
    oracles = {"oracle_safe": oracle_safe, "oracle_unconstrained": oracle_unconstrained}

    bandits = [
        BaselineBandit(alpha=0.7, lam=5.0),
        MaskedBandit(rules, alpha=0.55, lam=5.0),
        FilteredBandit(rules, alpha=0.45, lam=5.0, prior=prior),
    ]
    for policy in bandits:
        print(f"- {policy.name}: обучение")
        rng = np.random.default_rng(args.seed + 101)
        train_metrics, sampled = train_bandit(policy, train, args.days, args.seed, rules, rng)
        curves[policy.name] = learning_curve(sampled)
        print(f"- {policy.name}: оценка на отложенных профилях")
        metrics[train_metrics.name] = train_metrics.to_dict()
        metrics[policy.name + "_eval"] = evaluate_frozen(policy, evaluation, args.days, args.seed, rules).to_dict()

    print("- сбор логов ε-greedy")
    logs = collect_logs(train, args.days, args.seed, rules, epsilon=args.epsilon, max_logs=args.max_logs)
    write_logs(args.logs, logs)
    unsafe_logs = sum(1 for entry in logs if entry["unsafe"])
    print(f"  логов: {len(logs)} -> {args.logs} (небезопасных: {unsafe_logs})")

    config = {
        "seed": args.seed,
        "train_profiles": len(train),
        "eval_profiles": len(evaluation),
        "days": args.days,
        "train_decisions": len(train) * args.days,
        "eval_decisions": len(evaluation) * args.days,
        "log_decisions": len(logs),
        "epsilon": args.epsilon,
        "window": WINDOW,
    }
    results = build_metrics(metrics, oracles, curves, config)
    write_json(Path(args.out) / "metrics.json", results)

    # CSV кривых обучения
    out = Path(args.out) / "learning_curves.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        fh.write("policy,window_start,mean_reward,cumulative_mean\n")
        for policy_name, rows in curves.items():
            for row in rows:
                fh.write(
                    f"{policy_name},{row['window_start']},{row['mean_reward']},{row['cumulative_mean']}\n"
                )
    print(f"метрики: {Path(args.out) / 'metrics.json'} ({time.time() - started:.1f} c)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
