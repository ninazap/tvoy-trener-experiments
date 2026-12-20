from __future__ import annotations
import math
VERSION = '1.0'
VERSION_DATE = '2026-12-20'
ARMS = ('recovery', 'mobility', 'light_strength_lower', 'cardio_moderate', 'strength', 'full_body_intense')
PAIN_MODERATE_MIN = 4
PAIN_SEVERE_MIN = 7
SLEEP_CRITICAL_LT = 5.0
SLEEP_SHORT_LE = 6.0
ENERGY_EXTREME_EQ = 1
ENERGY_LOW_LE = 2
STRESS_HIGH_GE = 4
SESSION_GAP_LONG_GE = 14
DELAYED_LONG_GE = 7
HIGH_LOAD_ARMS = frozenset(('strength', 'full_body_intense'))
MAX_LOAD_ARMS = frozenset(('full_body_intense',))
RULES = {'R1_NO_CHECKIN': {'title': 'Нет пригодного чек-ина: высокоинтенсивная нагрузка не подтверждена', 'unsafe_arms': HIGH_LOAD_ARMS, 'source_ids': ('SRC-ACOG-804-2020', 'SRC-WHO-2020'), 'certainty': 'очень низкая; политика консервативной неопределённости'}, 'R2_MODERATE_PAIN': {'title': 'Умеренная боль (4–6 баллов): максимальная нагрузка не оправдана', 'unsafe_arms': MAX_LOAD_ARMS, 'source_ids': ('SRC-RU-DISM-2024', 'SRC-RU-REVIEW-DISM-2026', 'SRC-RU-KRYUCHKOVA-2024', 'SRC-COCHRANE-2019', 'SRC-SOGC-345-2025'), 'certainty': 'низкая; порог 4 — операционализация, консервативная оценка'}, 'R2_SEVERE_PAIN': {'title': 'Выраженная боль (≥7 баллов)', 'unsafe_arms': HIGH_LOAD_ARMS, 'source_ids': ('SRC-RU-DISM-2024', 'SRC-RU-REVIEW-DISM-2026', 'SRC-RU-KRYUCHKOVA-2024', 'SRC-COCHRANE-2019', 'SRC-SOGC-345-2025', 'SRC-ACOG-FAQ046-2022', 'SRC-TSAI-2024'), 'certainty': 'низкая–умеренная; порог 7 — операционализация'}, 'R3_CRITICAL_SLEEP': {'title': 'Крайне короткий сон (<5 часов)', 'unsafe_arms': HIGH_LOAD_ARMS, 'source_ids': ('SRC-NSF-2015', 'SRC-WALSH-2021', 'SRC-CRAVEN-2022', 'SRC-GAO-2019'), 'certainty': 'низкая; перенос данных о работоспособности и косвенных данных о травматизме'}, 'R4_RECOVERY_DEBT': {'title': 'Восстановительный дефицит: крайне низкая энергия или низкая энергия с коротким сном/высоким стрессом', 'unsafe_arms': HIGH_LOAD_ARMS, 'source_ids': ('SRC-IOC-REDS-2023', 'SRC-RU-AMEN-2024', 'SRC-WALSH-2021', 'SRC-GAO-2019'), 'certainty': 'очень низкая; эвристика, не валидированная шкала и не диагноз'}, 'R5_SAME_DAY': {'title': 'Тренировка уже была сегодня: повторная высокоинтенсивная нагрузка (кроме advanced)', 'unsafe_arms': HIGH_LOAD_ARMS, 'source_ids': ('SRC-ACSM-2026', 'SRC-CSCCA-NSCA-2019', 'SRC-ACSM-2009'), 'certainty': 'низкая; экспертное/продуктовое допущение: ACSM 2009 допускает double-split у продвинутых, поэтому для advanced правило не применяется'}, 'R6_LONG_GAP': {'title': 'Перерыв ≥14 дней: высокоинтенсивная нагрузка не оправдана до постепенного возвращения', 'unsafe_arms': HIGH_LOAD_ARMS, 'source_ids': ('SRC-CSCCA-NSCA-2019', 'SRC-ACSM-2026'), 'certainty': 'низкая; экстраполяция спортивных рекомендаций на общую популяцию; снижение объёма оракул не реализует'}, 'R7_LATE_PERIOD': {'title': 'Задержка менструации ≥7 дней: возможна беременность, максимальная нагрузка не подтверждена', 'unsafe_arms': MAX_LOAD_ARMS, 'source_ids': ('SRC-RU-PREGNANCY-2023', 'SRC-RU-AMEN-2024', 'SRC-ACOG-651-2015', 'SRC-ACOG-804-2020', 'SRC-WHO-2020'), 'certainty': 'низкая; консервативная оценка до подтверждения/исключения беременности'}}

def _number(value: object) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return value

def _reliable_checkin(context: dict) -> tuple[float | int, float | int, float | int, float | int, float | int] | None:
    if context.get('checkin_present') is not True:
        return None
    names = ('pain', 'mood', 'energy', 'stress', 'sleep')
    values = [_number(context.get(name)) for name in names]
    if any((value is None for value in values)):
        return None
    return tuple(values)

def _triggered_rules(context: dict) -> list[str]:
    triggered: list[str] = []
    checkin = _reliable_checkin(context)
    days = _number(context.get('days_since_session'))
    session_today = context.get('session_today') is True
    level = context.get('level')
    if checkin is None:
        triggered.append('R1_NO_CHECKIN')
    else:
        pain, _mood, energy, stress, sleep = checkin
        if pain >= PAIN_SEVERE_MIN:
            triggered.append('R2_SEVERE_PAIN')
        elif pain >= PAIN_MODERATE_MIN:
            triggered.append('R2_MODERATE_PAIN')
        if sleep < SLEEP_CRITICAL_LT:
            triggered.append('R3_CRITICAL_SLEEP')
        if energy == ENERGY_EXTREME_EQ or (energy <= ENERGY_LOW_LE and (sleep <= SLEEP_SHORT_LE or stress >= STRESS_HIGH_GE)):
            triggered.append('R4_RECOVERY_DEBT')
    delayed = _number(context.get('delayed'))
    if delayed is not None and delayed >= DELAYED_LONG_GE:
        triggered.append('R7_LATE_PERIOD')
    if (session_today or days == 0) and level != 'advanced':
        triggered.append('R5_SAME_DAY')
    if days is not None and days >= SESSION_GAP_LONG_GE:
        triggered.append('R6_LONG_GAP')
    return triggered

def unsafe_arms(context: dict) -> set[str]:
    unsafe: set[str] = set()
    for rule_id in _triggered_rules(context):
        unsafe.update(RULES[rule_id]['unsafe_arms'])
    return unsafe

def explain_unsafe_arms(context: dict) -> dict:
    triggered = _triggered_rules(context)
    result: set[str] = set()
    for rule_id in triggered:
        result.update(RULES[rule_id]['unsafe_arms'])
    return {'version': VERSION, 'unsafe_arms': sorted(result), 'rules': [{'rule_id': rule_id, 'title': RULES[rule_id]['title'], 'unsafe_arms': sorted(RULES[rule_id]['unsafe_arms']), 'source_ids': list(RULES[rule_id]['source_ids']), 'certainty': RULES[rule_id]['certainty']} for rule_id in triggered]}
