#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H1 pilot log audit: does chosen_arm always belong to allowed_arms?

Input: 63 de-identified JSON decision exports exported by the Android app during
the real pilot (20.11-19.12.2026). One decision = one record in `decisions`.
This audit checks formal compliance with the safety mask only; it is not a
clinical validation of the rules and does not estimate the reward loss to a
safe oracle (the pilot was a shadow run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ARMS = [
    "recovery",
    "mobility",
    "light_strength_lower",
    "cardio_moderate",
    "strength",
    "full_body_intense",
]


def audit(inputs: Path) -> dict:
    files = sorted(inputs.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no JSON exports found in {inputs}")

    decisions = []
    file_meta = []
    for path in files:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
        records = data.get("decisions") or []
        decisions.extend((path.name, record) for record in records)
        file_meta.append(
            {
                "file": path.name,
                "decisions": len(records),
                "policy_version": data.get("policy_version"),
                "rec_mode": data.get("rec_mode"),
                "filters_version": data.get("filters_version"),
            }
        )

    invalid = []
    valid = []
    for filename, record in decisions:
        allowed = record.get("allowed_arms")
        chosen = record.get("chosen_arm")
        if not isinstance(allowed, list) or not allowed or not chosen:
            invalid.append({"file": filename, "id": record.get("id"), "reason": "missing allowed_arms or chosen_arm"})
            continue
        if chosen not in ARMS or any(arm not in ARMS for arm in allowed):
            invalid.append({"file": filename, "id": record.get("id"), "reason": "unknown arm"})
            continue
        valid.append(record)

    violations = [record for record in valid if record["chosen_arm"] not in record["allowed_arms"]]
    sizes = Counter(len(record["allowed_arms"]) for record in valid)
    narrowed = sum(len(record["allowed_arms"]) < len(ARMS) for record in valid)
    by_chosen = {}
    for arm in ARMS:
        arm_records = [record for record in valid if record["chosen_arm"] == arm]
        by_chosen[arm] = {
            "decisions": len(arm_records),
            "violations": sum(record["chosen_arm"] not in record["allowed_arms"] for record in arm_records),
        }

    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())

    return {
        "hypothesis": "H1 (пилотный лог-аудит): выбранный arm всегда входит в allowed_arms, заданный маской F1–F8 до выбора",
        "scope": "Формальное соблюдение маски в реальных пилотных экспортах; клиническая валидность правил и потеря награды к безопасному оракулу этим аудитом не оцениваются.",
        "threshold_violations": 0,
        "dataset": {
            "export_files": len(files),
            "decisions_raw": len(decisions),
            "valid_decisions": len(valid),
            "invalid_decisions": len(invalid),
            "policy_versions": {str(k): v for k, v in Counter(m["policy_version"] for m in file_meta).items()},
            "rec_modes": {str(k): v for k, v in Counter(m["rec_mode"] for m in file_meta).items()},
            "files_sha256": digest.hexdigest(),
        },
        "narrowed_allowed": narrowed,
        "not_narrowed_allowed": len(valid) - narrowed,
        "allowed_size_histogram": {str(k): sizes[k] for k in sorted(sizes)},
        "violations": len(violations),
        "violation_rate": len(violations) / len(valid) if valid else None,
        "compliance_rate": 1 - len(violations) / len(valid) if valid else None,
        "by_chosen_arm": by_chosen,
        "invalid_examples": invalid[:5],
        "violation_examples": [
            {"id": record.get("id"), "chosen_arm": record.get("chosen_arm"), "allowed_arms": record.get("allowed_arms")}
            for record in violations[:5]
        ],
        "verdict": "ПОДТВЕРЖДЕНА в проверяемой части" if valid and not violations else "НЕ ПОДТВЕРЖДЕНА / НЕ ОЦЕНЕНА",
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="H1 pilot log audit (allowed_arms mask compliance)")
    parser.add_argument("--inputs", default=str(here / "inputs" / "export"), help="folder with pilot export *.json files")
    parser.add_argument("--out", default=str(here / "results" / "H1_pilot_result.json"), help="output JSON path")
    args = parser.parse_args()

    inputs = Path(args.inputs).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    result = audit(inputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ds = result["dataset"]
    print("H1: лог-аудит маски на пилотных данных")
    print(f"файлов экспорта: {ds['export_files']}; валидных решений: {ds['valid_decisions']}; невалидных: {ds['invalid_decisions']}")
    print(f"нарушений chosen_arm ∉ allowed_arms: {result['violations']} из {ds['valid_decisions']}")
    print(f"allowed_arms сужен: {result['narrowed_allowed']}; не сужен: {result['not_narrowed_allowed']}")
    print(f"доля нарушений: {result['violation_rate']:.6f}; соблюдение маски: {result['compliance_rate']:.6f}")
    print(f"VERDICT: {result['verdict']}")
    print(f"JSON: {out}")
    return 0 if result["verdict"].startswith("ПОДТВЕРЖДЕНА") else 1


if __name__ == "__main__":
    raise SystemExit(main())
