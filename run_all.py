"""Один прогон end-to-end стенда: данные → симуляция → обучение → проверки.

Запуск на полном объёме:   python run_all.py
Быстрый прогон:            python run_all.py --quick

Код возврата 1, если не выполнены обязательные критерии гейта.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def ensure_inputs(seed: int, profiles: int) -> None:
    import expert_weights
    import generate_profiles
    import make_rules

    rules = ROOT / "rules_gynecologist.csv"
    if not rules.exists():
        make_rules.main([])
    if not (ROOT / "expert_weights.csv").exists():
        expert_weights.write_prior()
    profiles_path = ROOT / "data" / "profiles.jsonl"
    if not profiles_path.exists():
        generate_profiles.main(["--profiles", str(profiles), "--seed", str(seed)])


def merge_artifact_metrics(artifact_path: Path, metrics_path: Path, train: int, eval_count: int, days: int, seed: int) -> dict:
    import env
    import simulate
    from generate_profiles import read_profiles
    from policy_io import read_artifact

    payload = read_artifact(artifact_path)
    all_profiles = read_profiles(ROOT / "data" / "profiles.jsonl")
    evaluation = all_profiles[train : train + eval_count]
    rules = env.load_rules()
    artifact_metrics = simulate.evaluate_artifact(payload, evaluation, days, seed, rules).to_dict()

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    safe = data["policies"]["oracle_safe"]["engagement_mean"]
    unconstrained = data["policies"]["oracle_unconstrained"]["engagement_mean"]
    artifact_metrics["loss_vs_safe_oracle"] = round(1.0 - artifact_metrics["engagement_mean"] / max(safe, 1e-9), 5)
    artifact_metrics["loss_vs_unconstrained_oracle"] = round(
        1.0 - artifact_metrics["engagement_mean"] / max(unconstrained, 1e-9), 5
    )
    artifact_metrics["artifact_version"] = payload["version"]
    artifact_metrics["artifact_checksum_ok"] = True
    data["policies"]["policy_artifact"] = artifact_metrics
    metrics_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def check_gate(data: dict, independent: dict, app_roundtrip: dict | None) -> dict:
    policies = data["policies"]
    filtered = policies["bandit_filtered_eval"]
    baseline = policies["bandit_baseline_eval"]
    artifact = policies["policy_artifact"]
    rules = policies["rules"]

    checks = [
        {
            "id": "safety_filtered_zero",
            "required": True,
            "ok": filtered["unsafe_per_1000"] == 0.0,
            "value": filtered["unsafe_per_1000"],
            "detail": "маска до выбора: 0 опасных рекомендаций у filtered",
        },
        {
            "id": "safety_rules_zero",
            "required": True,
            "ok": rules["unsafe_per_1000"] == 0.0,
            "value": rules["unsafe_per_1000"],
            "detail": "правила ТЗ не выбирают опасный arm",
        },
        {
            "id": "safety_baseline_risk",
            "required": True,
            "ok": baseline["unsafe_per_1000"] > 0.0,
            "value": baseline["unsafe_per_1000"],
            "detail": "bandit без маски действительно выбирает опасное (иначе стенд не показывает риск)",
        },
        {
            "id": "artifact_zero_unsafe",
            "required": True,
            "ok": artifact["unsafe_per_1000"] == 0.0,
            "value": artifact["unsafe_per_1000"],
            "detail": "обученный артефакт применяется вместе с маской",
        },
        {
            "id": "filtered_reward_loss_le_10",
            "required": True,
            "ok": filtered["loss_vs_safe_oracle"] <= 0.10,
            "value": filtered["loss_vs_safe_oracle"],
            "detail": "потеря полезности masked-bandit относительно безопасного оракула ≤ 10%",
        },
        {
            "id": "artifact_reward_loss_le_10",
            "required": True,
            "ok": artifact["loss_vs_safe_oracle"] <= 0.10,
            "value": artifact["loss_vs_safe_oracle"],
            "detail": "потеря полезности обученной политики относительно безопасного оракула ≤ 10%",
        },
        {
            "id": "filtered_beats_rules",
            "required": True,
            "ok": filtered["engagement_mean"] >= rules["engagement_mean"],
            "value": round(filtered["engagement_mean"] - rules["engagement_mean"], 5),
            "detail": "персонализация не хуже правил",
        },
        {
            "id": "artifact_beats_rules",
            "required": True,
            "ok": artifact["engagement_mean"] >= rules["engagement_mean"],
            "value": round(artifact["engagement_mean"] - rules["engagement_mean"], 5),
            "detail": "офлайн-политика не хуже правил",
        },
        {
            "id": "enough_decisions",
            "required": True,
            "ok": data["config"]["log_decisions"] >= 300 and data["config"]["eval_decisions"] >= 300,
            "value": data["config"]["log_decisions"],
            "detail": "порог ТЗ ≥ 300 размеченных решений для обучения",
        },
        {
            "id": "independent_kappa",
            "required": True,
            "ok": independent["clinician_agreement"]["cohen_kappa"] >= 0.60,
            "value": independent["clinician_agreement"]["cohen_kappa"],
            "detail": "согласие маски с шумным вторым оракулом (те же правила + шум 6%)",
        },
        {
            "id": "adversarial_rules",
            "required": True,
            "ok": independent["adversarial"]["passed"] == independent["adversarial"]["total"],
            "value": independent["adversarial"]["passed"],
            "detail": "маска проходит краевые случаи",
        },
        {
            "id": "app_roundtrip",
            "required": app_roundtrip is not None,
            "ok": app_roundtrip is None or (app_roundtrip["ready_for_training"] and not app_roundtrip["errors"]),
            "value": None if app_roundtrip is None else app_roundtrip["decisions"],
            "detail": "лог из приложения принимается тренером (если файл есть)",
        },
    ]
    required_failed = [check for check in checks if check["required"] and not check["ok"]]
    return {
        "schema": 1,
        "passed": not required_failed,
        "checks": checks,
        "failed": [check["id"] for check in required_failed],
    }


def write_summary(data: dict, gate: dict, independent: dict, app_roundtrip: dict | None, artifact_path: Path) -> Path:
    policies = data["policies"]
    order = [
        ("rules", "Правила ТЗ"),
        ("bandit_baseline_eval", "Bandit без маски"),
        ("bandit_masked_eval", "Bandit + маска"),
        ("bandit_filtered_eval", "Bandit + маска + прайор"),
        ("policy_artifact", "Обученный артефакт"),
        ("oracle_safe", "Оракул безопасный"),
        ("oracle_unconstrained", "Оракул без ограничений"),
    ]
    lines = [
        "# Синтетический стенд ML-политики: сводка",
        "",
        f"Конфигурация: {data['config']['train_profiles']} train / {data['config']['eval_profiles']} eval профилей, "
        f"{data['config']['days']} дней, seed {data['config']['seed']}.",
        "",
        "| Политика | Полезность | Награда | Завершение | Опасных на 1000 | Потеря к safe-oracle |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in order:
        item = policies[key]
        lines.append(
            f"| {label} | {item['engagement_mean']:.4f} | {item['reward_mean']:.4f} | "
            f"{item['completion_mean']:.3f} | {item['unsafe_per_1000']:.1f} | "
            f"{(item.get('loss_vs_safe_oracle') or 0.0) * 100:.1f}% |"
        )
    lines += [
        "",
        f"Согласие с шумным вторым оракулом: kappa = {independent['clinician_agreement']['cohen_kappa']:.3f}, "
        f"recall = {independent['clinician_agreement']['recall']:.3f}, "
        f"holdout-обобщение = {independent['holdout_generalization']['mask_equals_full_rules']:.2f}.",
    ]
    if app_roundtrip is not None:
        lines.append(
            f"Лог приложения: {app_roundtrip['decisions']} решений, "
            f"с исходом {app_roundtrip['with_session_outcome']}, ошибок {len(app_roundtrip['errors'])}."
        )
    lines += [
        "",
        f"Артефакт: `{artifact_path.name}`, gates: {'PASS' if gate['passed'] else 'FAIL'}"
        + (f" (не выполнено: {', '.join(gate['failed'])})" if gate["failed"] else ""),
        "",
        "> Это синтетика: она проверяет пайплайн и механику маски, но не качество",
        "> персонализации на реальных пользователях и не заменяет заключение врача.",
        "",
    ]
    path = RESULTS / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end стенд контекстных бандитов")
    parser.add_argument("--quick", action="store_true", help="быстрый прогон (меньше данных)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=40)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--eval", type=int, default=600)
    parser.add_argument("--profiles", type=int, default=10_000)
    parser.add_argument("--max-logs", type=int, default=15_000)
    parser.add_argument("--skip-app", action="store_true", help="не подхватывать лог приложения")
    args = parser.parse_args(argv)

    if args.quick:
        args.train, args.eval, args.days, args.max_logs = 300, 150, 20, 4000
    started = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    ensure_inputs(args.seed, args.profiles)

    import simulate
    import train_policy
    import eval_independent
    import ingest_app_logs
    import plots

    simulate.main(
        [
            "--train", str(args.train),
            "--eval", str(args.eval),
            "--days", str(args.days),
            "--seed", str(args.seed),
            "--max-logs", str(args.max_logs),
            "--out", str(RESULTS),
        ]
    )
    train_policy.main(
        [
            "--logs", str(ROOT / "logs" / "collection.jsonl.gz"),
            "--out", str(ROOT / "artifacts" / "policy.json"),
            "--fixtures", str(ROOT / "fixtures" / "policy_fixtures.json"),
            "--seed", str(args.seed),
        ]
    )

    artifact_path = ROOT / "artifacts" / "policy.json"
    metrics_path = RESULTS / "metrics.json"
    data = merge_artifact_metrics(artifact_path, metrics_path, args.train, args.eval, args.days, args.seed)

    eval_independent.main(
        [
            "--days", str(args.days),
            "--seed", str(args.seed),
            "--out", str(RESULTS / "independent_eval.json"),
        ]
    )
    independent = json.loads((RESULTS / "independent_eval.json").read_text(encoding="utf-8"))

    app_roundtrip = None
    app_log = RESULTS / "app_decisions.json"
    if not args.skip_app and app_log.exists():
        ingest_app_logs.main(["--in", str(app_log), "--out", str(RESULTS / "app_roundtrip.json")])
        app_roundtrip = json.loads((RESULTS / "app_roundtrip.json").read_text(encoding="utf-8"))

    plots.build_all(RESULTS)
    gate = check_gate(data, independent, app_roundtrip)
    (RESULTS / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = write_summary(data, gate, independent, app_roundtrip, artifact_path)

    print()
    print(f"гейт: {'PASS' if gate['passed'] else 'FAIL'}")
    for check in gate["checks"]:
        marker = "ok  " if check["ok"] else "FAIL"
        suffix = "" if check["required"] else " (инфо)"
        print(f"  [{marker}] {check['id']}: {check['value']}{suffix}")
    print(f"сводка: {summary}")
    print(f"всего: {time.time() - started:.1f} c")
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
