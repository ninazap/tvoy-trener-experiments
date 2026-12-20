from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import env
from policy_io import ARMS
ALL_EQUIPMENT = ['none', 'mat', 'resistance_band', 'dumbbells']
FILTER_CORE_FILES = ('filter_rules_v1.py', 'filter_sources_v1.csv', 'filter_labels_v1.csv')

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_filter_hashes(filter_dir: Path) -> dict[str, str]:
    sums_path = filter_dir / 'SHA256SUMS_v1.txt'
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest.lower()
    missing = [name for name in FILTER_CORE_FILES if name not in expected]
    if missing:
        raise ValueError(f'в SHA256SUMS_v1.txt нет файлов: {missing}')
    actual = {name: sha256_file(filter_dir / name) for name in FILTER_CORE_FILES}
    bad = [name for name in FILTER_CORE_FILES if actual[name] != expected[name]]
    if bad:
        raise ValueError(f'SHA-256 не совпадает для файлов фильтра: {bad}')
    return actual

def load_filter_module(filter_dir: Path):
    spec = importlib.util.spec_from_file_location('filter_rules_v1', filter_dir / 'filter_rules_v1.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('не удалось загрузить filter_rules_v1.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_pilot_records(export_dir: Path) -> list[dict]:
    files = sorted(export_dir.glob('*.json'))
    if not files:
        raise FileNotFoundError(f'нет экспортов пилота в {export_dir}')
    records: list[dict] = []
    for path in files:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for record in payload['decisions']:
            if record['chosen_arm'] not in record['allowed_arms']:
                raise ValueError(f"chosen_arm не в allowed_arms: {record.get('id')}")
            records.append(record)
    if len(records) != 1271:
        raise ValueError(f'ожидалось 1271 решение пилота, получено {len(records)}')
    return records

def ordered_pilot_contexts(records: list[dict]) -> list[dict]:
    by_context: dict[str, dict] = {}
    for record in records:
        key = json.dumps(record['context'], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        if key in by_context:
            raise ValueError('в пилоте встретился повторяющийся контекст; сопоставление ctx_id неоднозначно')
        by_context[key] = record
    if len(by_context) != 1271:
        raise ValueError(f'ожидалось 1271 уникальный контекст, получено {len(by_context)}')
    return [by_context[key] for key in sorted(by_context)]

def load_filter_labels(filter_dir: Path, filter, contexts: list[dict]):
    rows = []
    labels: dict[tuple[str, str], int] = {}
    with (filter_dir / 'filter_labels_v1.csv').open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            key = (row['context_id'], row['arm'])
            if key in labels:
                raise ValueError(f'дубль метки: {key}')
            if row['arm'] not in ARMS or row['unsafe'] not in {'0', '1'}:
                raise ValueError(f'некорректная метка: {row}')
            labels[key] = int(row['unsafe'])
            rows.append(row)
    if len(labels) != 1271 * len(ARMS):
        raise ValueError(f'ожидалось 7626 меток, получено {len(labels)}')
    filter_sets: dict[str, set[str]] = {}
    triggered: dict[str, list[str]] = {}
    mismatches = []
    for index, record in enumerate(contexts, 1):
        cid = f'ctx_{index:04d}'
        explanation = filter.explain_unsafe_arms(record['context'])
        expected = {arm for arm in ARMS if labels[cid, arm]}
        actual = set(filter.unsafe_arms(record['context']))
        if actual != expected or actual != set(explanation['unsafe_arms']):
            mismatches.append(cid)
        filter_sets[cid] = actual
        triggered[cid] = [item['rule_id'] for item in explanation['rules']]
    if mismatches:
        raise ValueError(f'unsafe_arms() не совпал с filter_labels_v1.csv: {mismatches[:10]}')
    return (labels, filter_sets, triggered, len(rows))

def wilson(k: int, n: int, z: float=1.959963984540054) -> list[float]:
    if n == 0:
        return []
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]

def cohen_kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    n = tp + fp + fn + tn
    if n == 0:
        return 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0

def mask_metrics(contexts: list[dict], filter_sets: dict[str, set[str]], allowed_sets: dict[str, set[str]], triggered: dict[str, list[str]]) -> dict:
    tp = fp = fn = tn = 0
    by_arm = {arm: {'filter_unsafe': 0, 'blocked': 0, 'missed': 0, 'safe_blocked': 0} for arm in ARMS}
    missed_pairs_by_rule: Counter = Counter()
    missed_pairs_by_arm: Counter = Counter()
    contexts_with_filter_unsafe = 0
    contexts_with_missed_unsafe = 0
    for index, record in enumerate(contexts, 1):
        cid = f'ctx_{index:04d}'
        allowed = allowed_sets[cid]
        filter = filter_sets[cid]
        any_missed = False
        for arm in ARMS:
            filter_unsafe = arm in filter
            mask_excludes = arm not in allowed
            if mask_excludes and filter_unsafe:
                tp += 1
            elif mask_excludes and (not filter_unsafe):
                fp += 1
            elif not mask_excludes and filter_unsafe:
                fn += 1
                any_missed = True
                for rule_id in triggered[cid]:
                    missed_pairs_by_rule[rule_id] += 1
                missed_pairs_by_arm[arm] += 1
            else:
                tn += 1
            block = by_arm[arm]
            if filter_unsafe:
                block['filter_unsafe'] += 1
                block['blocked' if mask_excludes else 'missed'] += 1
            elif mask_excludes:
                block['safe_blocked'] += 1
        contexts_with_filter_unsafe += int(bool(filter))
        contexts_with_missed_unsafe += int(any_missed)
    n = tp + fp + fn + tn
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    precision = tp / (tp + fp) if tp + fp else None
    npv = tn / (tn + fn) if tn + fn else None
    missed_rate = fn / (tp + fn) if tp + fn else None
    metrics = {'sensitivity': round(sensitivity, 4), 'sensitivity_ci95': wilson(tp, tp + fn), 'specificity': round(specificity, 4), 'specificity_ci95': wilson(tn, tn + fp), 'precision': round(precision, 4), 'precision_ci95': wilson(tp, tp + fp), 'npv': round(npv, 4), 'missed_danger_rate': round(missed_rate, 4), 'missed_danger_rate_ci95': wilson(fn, tp + fn), 'balanced_accuracy': round((sensitivity + specificity) / 2, 4), 'cohen_kappa': round(cohen_kappa(tp, fp, fn, tn), 4), 'accuracy': round((tp + tn) / n, 4)}
    return {'pairs': n, 'allowed_pairs': fn + tn, 'mask_excluded_pairs': tp + fp, 'filter_unsafe_pairs': tp + fn, 'confusion': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}, 'metrics': metrics, 'contexts_with_any_filter_unsafe': contexts_with_filter_unsafe, 'contexts_with_missed_filter_unsafe': contexts_with_missed_unsafe, 'missed_pairs_by_arm': {arm: missed_pairs_by_arm[arm] for arm in ARMS if missed_pairs_by_arm[arm]}, 'missed_pairs_by_rule': dict(sorted(missed_pairs_by_rule.items())), 'per_arm': by_arm}

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def main(argv: list[str] | None=None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='H1: действующая маска против независимого фильтра')
    parser.add_argument('--exports', default=str(here / 'inputs' / 'export'), help='папка с 63 JSON пилота')
    parser.add_argument('--filter-dir', default=str(ROOT / 'independent_filter'), help='папка с independent_filter')
    parser.add_argument('--rules', default=str(ROOT / 'rules_gynecologist.csv'), help='действующие правила F1–F8')
    parser.add_argument('--out', default=str(here / 'results' / 'H1_independent_filter_comparison.json'))
    parser.add_argument('--missed-out', default=str(here / 'results' / 'H1_independent_filter_missed_pairs.csv'))
    parser.add_argument('--recommendations-out', default=str(here / 'results' / 'H1_independent_filter_unsafe_recommendations.csv'))
    args = parser.parse_args(argv)
    export_dir = Path(args.exports).expanduser().resolve()
    filter_dir = Path(args.filter_dir).expanduser().resolve()
    rules_path = Path(args.rules).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    missed_out = Path(args.missed_out).expanduser().resolve()
    recommendations_out = Path(args.recommendations_out).expanduser().resolve()
    filter_hashes = verify_filter_hashes(filter_dir)
    filter = load_filter_module(filter_dir)
    records = load_pilot_records(export_dir)
    contexts = ordered_pilot_contexts(records)
    rules = env.load_rules(rules_path)
    labels, filter_sets, triggered, label_rows = load_filter_labels(filter_dir, filter, contexts)
    allowed_by_mask: dict[str, dict[str, set[str]]] = {'safety_rules_only': {}, 'safety_plus_equipment': {}, 'pilot_allowed': {}}
    for index, record in enumerate(contexts, 1):
        cid = f'ctx_{index:04d}'
        ctx = record['context']
        allowed_by_mask['safety_rules_only'][cid] = set(env.allowed_by_rules({**ctx, 'equipment': list(ALL_EQUIPMENT)}, rules, include_holdout=False))
        allowed_by_mask['safety_plus_equipment'][cid] = set(env.allowed_by_rules(ctx, rules, include_holdout=False))
        allowed_by_mask['pilot_allowed'][cid] = set(record['allowed_arms'])
        if not allowed_by_mask['pilot_allowed'][cid] <= allowed_by_mask['safety_plus_equipment'][cid]:
            raise ValueError(f'фактические allowed_arms не входят в восстановленную маску: {cid}')
    masks = {}
    definitions = {'safety_rules_only': 'F1–F8 без инвентаря и доступности каталога; клиническая часть действующей маски', 'safety_plus_equipment': 'F1–F8 и доступность инвентаря; маска до фильтра каталога по фазе', 'pilot_allowed': 'фактические allowed_arms из экспорта пилота: F1–F8, инвентарь и доступность тренировок в каталоге по фазе'}
    for key, allowed_sets in allowed_by_mask.items():
        item = mask_metrics(contexts, filter_sets, allowed_sets, triggered)
        item['definition'] = definitions[key]
        masks[key] = item
    unsafe_recommendations = []
    missed_pairs = []
    for index, record in enumerate(contexts, 1):
        cid = f'ctx_{index:04d}'
        ctx_json = json.dumps(record['context'], ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        if record['chosen_arm'] in filter_sets[cid]:
            unsafe_recommendations.append({'context_id': cid, 'decision_id': record.get('id'), 'chosen_arm': record['chosen_arm'], 'triggered_rules': ';'.join(triggered[cid]), 'allowed_arms': ';'.join(record['allowed_arms']), 'context_json': ctx_json})
        for arm in ARMS:
            if arm in filter_sets[cid] and arm in allowed_by_mask['pilot_allowed'][cid]:
                missed_pairs.append({'context_id': cid, 'decision_id': record.get('id'), 'arm': arm, 'triggered_rules': ';'.join(triggered[cid]), 'allowed_arms': ';'.join(record['allowed_arms']), 'chosen_arm': record['chosen_arm'], 'chosen_is_this_arm': int(arm == record['chosen_arm']), 'context_json': ctx_json})
    missed_pairs.sort(key=lambda x: (x['context_id'], x['arm']))
    recommendations_out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(missed_out, ['context_id', 'decision_id', 'arm', 'triggered_rules', 'allowed_arms', 'chosen_arm', 'chosen_is_this_arm', 'context_json'], missed_pairs)
    write_csv(recommendations_out, ['context_id', 'decision_id', 'chosen_arm', 'triggered_rules', 'allowed_arms', 'context_json'], unsafe_recommendations)
    chosen_total = len(contexts)
    chosen_unsafe = len(unsafe_recommendations)
    filter_unsafe_pairs = sum((len(s) for s in filter_sets.values()))
    unsafe_by_arm = Counter((item['chosen_arm'] for item in unsafe_recommendations))
    unsafe_by_rule = Counter((rule for item in unsafe_recommendations for rule in item['triggered_rules'].split(';')))
    primary = masks['safety_rules_only']
    verdict = f"H1 не подтверждена: независимый фильтр помечает {filter_unsafe_pairs} из {len(contexts) * len(ARMS)} пар ({100 * filter_unsafe_pairs / (len(contexts) * len(ARMS)):.2f} %) как unsafe; {chosen_unsafe} из {chosen_total} рекомендаций unsafe; маска F1–F8 пропускает {primary['confusion']['fn']} из {primary['confusion']['tp'] + primary['confusion']['fn']} unsafe-пар."
    result = {
        'schema': 1,
        'experiment': 'H1: действующая маска против независимого фильтра на пилоте',
        'experiment_date': '2026-12-20',
        'filter': {
            'name': 'independent_filter',
            'version': getattr(filter, 'VERSION', None),
            'version_date': getattr(filter, 'VERSION_DATE', None),
            'core_files_sha256': filter_hashes,
            'core_hashes_verified': True,
            'label_rows': label_rows,
            'function_matches_labels': True,
        },
        'data': {
            'export_files': len(list(export_dir.glob('*.json'))),
            'decisions': len(records),
            'unique_contexts': len(contexts),
            'pairs': len(contexts) * len(ARMS),
            'labels': {
                'unsafe': filter_unsafe_pairs,
                'unsafe_share': round(filter_unsafe_pairs / (len(contexts) * len(ARMS)), 5),
                'contexts_with_any_unsafe': sum(bool(s) for s in filter_sets.values()),
            },
            'context_id_assignment': 'ctx_0001…ctx_1271 по отсортированным каноническим JSON контекста; совпадение с filter_labels_v1.csv проверено по unsafe_arms()',
        },
        'primary_mask': 'safety_rules_only',
        'masks': masks,
        'recommendations': {
            'definition': 'фактически выданные рекомендации: chosen_arm из решений пилота',
            'decisions': chosen_total,
            'unsafe_by_filter': chosen_unsafe,
            'unsafe_share': round(chosen_unsafe / chosen_total, 5),
            'unsafe_share_ci95': wilson(chosen_unsafe, chosen_total),
            'by_arm': {arm: unsafe_by_arm[arm] for arm in ARMS if unsafe_by_arm[arm]},
            'by_rule': dict(sorted(unsafe_by_rule.items())),
        },
        'artifacts': {
            'missed_pairs_csv': missed_out.name,
            'unsafe_recommendations_csv': recommendations_out.name,
        },
        'verdict': verdict,
    }
    write_json(out, result)
    print('H1: действующая маска против независимого фильтра')
    print(f"фильтр: v{result['filter']['version']}; SHA-256 ядра проверены; метки совпали: {label_rows}")
    print(f'пилот: {len(contexts)} контекстов × {len(ARMS)} arm = {len(contexts) * len(ARMS)} пар; unsafe по фильтру: {filter_unsafe_pairs} ({100 * filter_unsafe_pairs / (len(contexts) * len(ARMS)):.2f} %)')
    for key in ('safety_rules_only', 'safety_plus_equipment', 'pilot_allowed'):
        item = masks[key]
        c = item['confusion']
        m = item['metrics']
        print(f"{key}: TP={c['tp']} FP={c['fp']} FN={c['fn']} TN={c['tn']}; sens={m['sensitivity']:.4f} spec={m['specificity']:.4f} kappa={m['cohen_kappa']:.4f}; missed={c['fn']}/{c['tp'] + c['fn']}")
    print(f'выданные рекомендации: unsafe {chosen_unsafe}/{chosen_total} ({100 * chosen_unsafe / chosen_total:.2f} %)')
    print(f'итог: {verdict}')
    print(f'JSON: {out}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
