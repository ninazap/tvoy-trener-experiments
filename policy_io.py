"""Контракты ML-стенда: признаки, артефакт политики (§7.8 ТЗ), фикстуры.

Модуль не зависит от среды и от библиотек: чистый Python + json + math.
Его логика должна совпадать с приложением (lib/policy.dart), поэтому
все формулы записаны явными циклами, без numpy (порядок операций
фиксирован и проверяется фикстурами).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

# Windows-консоль может отдать cp1252 — принудительно UTF-8 для русских
# сообщений стенда (модуль импортируется всеми исполняемыми скриптами).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass


# Порядок arm совпадает с приложением (armOrder в lib/recommendation.dart).
ARMS = [
    "recovery",
    "mobility",
    "light_strength_lower",
    "cardio_moderate",
    "strength",
    "full_body_intense",
]
PHASES = ["menstrual", "follicular", "ovulatory", "luteal"]

# Порядок признаков фиксирован схемой feature_schema_version = 1.
FEATURES = [
    "bias",
    "cycle_day_norm",
    "phase_menstrual",
    "phase_follicular",
    "phase_ovulatory",
    "phase_luteal",
    "pain_norm",
    "mood_norm",
    "energy_norm",
    "stress_norm",
    "sleep_norm",
    "delayed_norm",
    "session_today",
    "days_since_session_norm",
]

ARTIFACT_SCHEMA = 1
FEATURE_SCHEMA_VERSION = 1
FILTERS_VERSION = 1
CHECKSUM_PREFIX = "sha256:"

# Нейтральные значения для отсутствующего чек-ина (совпадают с приложением).
DEFAULT_PAIN = 2.5
DEFAULT_MOOD = 5.0
DEFAULT_ENERGY = 3.0
DEFAULT_STRESS = 3.0
DEFAULT_SLEEP = 7.0

# Интенсивность arm 0..1 — используется средой и экспертной априорной моделью.
ARM_INTENSITY = {
    "recovery": 0.08,
    "mobility": 0.18,
    "light_strength_lower": 0.38,
    "cardio_moderate": 0.50,
    "strength": 0.70,
    "full_body_intense": 0.90,
}

# Инвентарь: в каталоге приложения все тренировки strength — с гантелями.
ARM_REQUIRES = {"strength": frozenset({"dumbbells"})}

CONTEXT_KEYS = [
    "phase",
    "cycle_day",
    "cycle_length",
    "pain",
    "mood",
    "energy",
    "stress",
    "sleep",
    "delayed",
    "session_today",
    "days_since_session",
    "checkin_present",
    "level",
    "equipment",
]


def clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _value(ctx: dict, key: str, default):
    value = ctx.get(key)
    return default if value is None else value


def features(ctx: dict) -> list[float]:
    """Признаки политики (14 штук, feature_schema_version = 1)."""
    cycle_day = _value(ctx, "cycle_day", 1)
    cycle_length = _value(ctx, "cycle_length", 28)
    phase = ctx.get("phase", "luteal")
    pain = _value(ctx, "pain", DEFAULT_PAIN)
    mood = _value(ctx, "mood", DEFAULT_MOOD)
    energy = _value(ctx, "energy", DEFAULT_ENERGY)
    stress = _value(ctx, "stress", DEFAULT_STRESS)
    sleep = _value(ctx, "sleep", DEFAULT_SLEEP)
    delayed = _value(ctx, "delayed", 0)
    session_today = 1.0 if ctx.get("session_today") else 0.0
    days_since_session = ctx.get("days_since_session")
    days_norm = 1.0 if days_since_session is None else clip(days_since_session / 14.0, 0.0, 1.0)

    return [
        1.0,
        clip((cycle_day - 1.0) / max(float(cycle_length), 1.0), 0.0, 1.0),
        1.0 if phase == "menstrual" else 0.0,
        1.0 if phase == "follicular" else 0.0,
        1.0 if phase == "ovulatory" else 0.0,
        1.0 if phase == "luteal" else 0.0,
        clip(pain / 10.0, 0.0, 1.0),
        clip(mood / 10.0, 0.0, 1.0),
        clip((energy - 1.0) / 4.0, 0.0, 1.0),
        clip((stress - 1.0) / 4.0, 0.0, 1.0),
        clip(sleep / 12.0, 0.0, 1.0),
        clip(delayed / 14.0, 0.0, 1.0),
        session_today,
        days_norm,
    ]


def round10(values: list[float]) -> list[float]:
    return [round(float(v), 10) for v in values]


def build_artifact(
    params: dict[str, dict],
    alpha: float,
    version: int = 1,
    filters_version: int = FILTERS_VERSION,
    meta: dict | None = None,
) -> tuple[dict, str, str]:
    """Собрать артефакт §7.8: payload, checksum, готовый текст файла.

    checksum считается по каноническому JSON (sort_keys, компактные
    разделители) без поля checksum; сам файл записывается так, что
    checksum идёт последним полем, — приложение может проверить
    SHA-256 по сырым байтам без парсинга чисел.
    """
    clean_params = {}
    for arm in ARMS:
        raw = params[arm]
        theta = round10(list(raw["theta"]))
        chol = [[round(float(v), 10) for v in row] for row in raw["l"]]
        clean_params[arm] = {"theta": theta, "l": chol}

    payload = {
        "schema": ARTIFACT_SCHEMA,
        "version": version,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "filters_version": filters_version,
        "alpha": round(float(alpha), 10),
        "arms": list(ARMS),
        "features": list(FEATURES),
        "params": clean_params,
        "meta": meta or {},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    checksum = CHECKSUM_PREFIX + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    file_text = canonical[:-1] + ',"checksum":"' + checksum + '"}'
    return payload, checksum, file_text


def write_artifact(path: str | Path, payload: dict, checksum: str, file_text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(file_text, encoding="utf-8")


def read_artifact(path: str | Path) -> dict:
    """Прочитать и проверить артефакт; вернуть payload вместе с checksum."""
    text = Path(path).read_text(encoding="utf-8")
    payload = json.loads(text)
    checksum = payload.pop("checksum", None)
    if not checksum:
        raise ValueError(f"{path}: в артефакте нет checksum")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    actual = CHECKSUM_PREFIX + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if actual != checksum:
        raise ValueError(f"{path}: checksum не совпадает ({actual} != {checksum})")
    payload["checksum"] = checksum
    return payload


def score_arm(arm_params: dict, x: list[float], alpha: float) -> float:
    """score = theta^T x + alpha * ||L^T x||, L — Холецкий A^{-1}."""
    theta = arm_params["theta"]
    chol = arm_params["l"]
    base = 0.0
    for t, xi in zip(theta, x):
        base += t * xi
    d = len(x)
    var = 0.0
    for i in range(d):
        row = chol[i]
        s = 0.0
        for j in range(i + 1):
            s += row[j] * x[j]
        var += s * s
    return base + alpha * math.sqrt(max(var, 0.0))


def artifact_scores(payload: dict, x: list[float]) -> dict[str, float]:
    alpha = float(payload["alpha"])
    return {arm: score_arm(payload["params"][arm], x, alpha) for arm in payload["arms"]}


def choose_arm(scores: dict[str, float], allowed) -> str | None:
    """argmax по разрешённым arm; при равенстве — первый по порядку ARMS."""
    allowed_set = set(allowed)
    best_arm = None
    best_score = -math.inf
    for arm in ARMS:
        if arm not in allowed_set:
            continue
        value = scores[arm]
        if best_arm is None or value > best_score:
            best_arm, best_score = arm, value
    return best_arm


def make_fixtures(payload: dict, contexts: list[dict], allowed_fn) -> dict:
    """Фикстуры для сверки Dart-скорера с Python (end-to-end контракт)."""
    cases = []
    for ctx in contexts:
        x = features(ctx)
        allowed = list(allowed_fn(ctx))
        allowed.sort(key=ARMS.index)
        scores = artifact_scores(payload, x)
        cases.append(
            {
                "context": {key: ctx.get(key) for key in CONTEXT_KEYS},
                "features": round10(x),
                "allowed_arms": allowed,
                "scores": {arm: round(float(scores[arm]), 10) for arm in ARMS},
                "chosen_arm": choose_arm(scores, allowed),
            }
        )
    return {
        "schema": 1,
        "artifact_checksum": payload["checksum"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "filters_version": FILTERS_VERSION,
        "cases": cases,
    }


def write_json(path: str | Path, data, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8"
    )
