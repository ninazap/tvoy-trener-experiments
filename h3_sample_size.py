# -*- coding: utf-8 -*-
"""H3: достаточно ли 300 сессий логов, чтобы офлайн-политика не уступала правилам.

Гипотеза H3: «Если обучить политику LinUCB на 300 сессиях (порог из ТЗ),
то она не уступает правилам R1–R8 по накопленной награде.»

Дизайн:
  * логи — ml-stand/logs/collection.jsonl.gz (15 000 записей ε-greedy, ε = 0,2);
  * одна запись лога = одно размеченное решение (контекст + выбранный arm + награда);
  * для N = 100, 300, 1 000, 3 000 — 30 случайных подвыборок без возвращения;
    для N = 15 000 — весь файл;
  * обучение: train_policy.fit_from_logs (lam = 2.0, IPS-веса, экспертный приор);
  * артефакт: alpha = 0.25; оценка на 600 отложенных профилях × 40 дней (seed 42),
    то же, что simulate.evaluate_artifact;
  * база: правила R1–R8 на тех же 24 000 решениях (reward 0.7537).

Результат пишется в results/h3_sample_size.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import env  # noqa: E402
import simulate  # noqa: E402
import train_policy  # noqa: E402
from expert_weights import load_prior  # noqa: E402
from generate_profiles import read_profiles  # noqa: E402
from policy_io import ARMS, build_artifact, features  # noqa: E402

DAYS = 40
SEED = 42
ALPHA = 0.25
LAM = 2.0
N_DRAWS = 30
NS = [100, 300, 1000, 3000, 15000]


def build_eval(profiles, rules):
    xs, allowed, ctxs, profs = [], [], [], []
    for profile in profiles:
        for ctx in simulate._iter_profile(profile, DAYS, SEED):
            xs.append(features(ctx))
            allowed.append([arm in env.allowed_by_rules(ctx, rules) for arm in ARMS])
            ctxs.append(ctx)
            profs.append(profile)
    return np.asarray(xs, dtype=float), np.asarray(allowed), ctxs, profs


def vector_scores(payload, x):
    alpha = float(payload["alpha"])
    out = np.zeros((len(x), len(ARMS)))
    for i, arm in enumerate(ARMS):
        theta = np.asarray(payload["params"][arm]["theta"])
        chol = np.asarray(payload["params"][arm]["l"])
        out[:, i] = x @ theta + alpha * np.sqrt(((x @ chol.T) ** 2).sum(axis=1))
    return out


def reward_mean(payload, x, allowed, ctxs, profs, rules):
    scores = vector_scores(payload, x)
    scores[~allowed] = -1e9
    chosen = scores.argmax(axis=1)
    total = 0.0
    for i in range(len(x)):
        arm = ARMS[int(chosen[i])]
        full = env.allowed_by_rules(ctxs[i], rules, include_holdout=True)
        total += env.expected_reward(ctxs[i], profs[i], arm, full)
    return total / len(x)


def train_and_eval(sub_logs, prior, x, allowed, ctxs, profs, rules):
    params = train_policy.fit_from_logs(sub_logs, prior, lam=LAM, ips=True)
    payload, _checksum, _text = build_artifact(params, alpha=ALPHA, version=1, meta={"decisions": len(sub_logs)})
    return reward_mean(payload, x, allowed, ctxs, profs, rules)


def main():
    t0 = time.time()
    logs = simulate.read_logs(ROOT / "logs" / "collection.jsonl.gz")
    profiles = read_profiles(ROOT / "data" / "profiles.jsonl")
    rules = env.load_rules()
    prior = load_prior()
    evaluation = profiles[2000:2600]
    x, allowed, ctxs, profs = build_eval(evaluation, rules)

    rules_metrics = simulate.simulate_rules(evaluation, DAYS, SEED, rules).to_dict()
    baseline_reward = rules_metrics["reward_mean"]
    print(f"логи: {len(logs)}; отложенных профилей: {len(evaluation)}; правила: {baseline_reward}", flush=True)

    result = {
        "hypothesis": "H3: на 300 сессиях политика LinUCB не уступает правилам R1–R8 по накопленной награде",
        "design": {
            "logs": 15000,
            "sessions_definition": "одна запись лога = одно размеченное решение (контекст + arm + награда)",
            "days": DAYS,
            "seed": SEED,
            "alpha": ALPHA,
            "lam": LAM,
            "ips": True,
            "draws_per_n": N_DRAWS,
            "eval_profiles": len(evaluation),
            "eval_decisions": len(x),
        },
        "rules_reward": baseline_reward,
        "random": {},
        "sequential_first_n": {},
    }

    # Случайные подвыборки
    for n in NS:
        if n == 15000:
            draws = [[int(i) for i in range(15000)]]
        else:
            draws = []
            for k in range(N_DRAWS):
                rng = np.random.default_rng(1000 + k)
                draws.append(sorted(int(i) for i in rng.choice(len(logs), n, replace=False)))
        vals = []
        for idx in draws:
            sub = [logs[i] for i in idx]
            values = train_and_eval(sub, prior, x, allowed, ctxs, profs, rules)
            vals.append(round(float(values), 5))
        arr = np.array(vals)
        result["random"][str(n)] = {
            "n_draws": len(vals),
            "mean": round(float(arr.mean()), 5),
            "sd": round(float(arr.std(ddof=1)) if len(vals) > 1 else 0.0, 5),
            "min": round(float(arr.min()), 5),
            "max": round(float(arr.max()), 5),
            "share_not_worse_than_rules": round(float((arr >= baseline_reward).mean()), 3),
        }
        print(f"N={n}: mean {arr.mean():.4f} sd {arr.std(ddof=1) if len(vals)>1 else 0:.4f} "
              f"min {arr.min():.4f} max {arr.max():.4f}", flush=True)

    # Последовательные первые N логов (как если бы логи копились с нуля)
    for n in NS[:-1]:
        sub = logs[:n]
        v = train_and_eval(sub, prior, x, allowed, ctxs, profs, rules)
        result["sequential_first_n"][str(n)] = round(float(v), 5)
        print(f"sequential first {n}: {v:.4f}", flush=True)

    out = ROOT / "results" / "h3_sample_size.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved:", out, "time", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
