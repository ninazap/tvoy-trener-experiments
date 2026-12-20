from __future__ import annotations
import json
import unittest
from pathlib import Path
import numpy as np
import env
import policy_io
from bandit_baseline import LinUCB
from ingest_app_logs import reward_from_entry, reward_from_session, validate
from policy_io import ARMS
ROOT = Path(__file__).parent

def base_context(**overrides) -> dict:
    context = {'phase': 'luteal', 'cycle_day': 18, 'cycle_length': 28, 'pain': 3, 'mood': 6, 'energy': 4, 'stress': 3, 'sleep': 7.5, 'delayed': 0, 'session_today': False, 'days_since_session': 2, 'checkin_present': True, 'level': 'intermediate', 'equipment': ['none']}
    context.update(overrides)
    return context

class FeaturesTest(unittest.TestCase):

    def test_length_and_order(self):
        x = policy_io.features(base_context())
        self.assertEqual(len(x), 14)
        self.assertEqual(x[0], 1.0)
        self.assertAlmostEqual(x[1], 17 / 28, places=9)
        self.assertEqual(sum(x[2:6]), 1.0)

    def test_missing_checkin_uses_neutral_values(self):
        x = policy_io.features(base_context(pain=None, mood=None, energy=None, stress=None, sleep=None, checkin_present=False))
        self.assertEqual(len(x), 14)
        self.assertAlmostEqual(x[6], 0.25)
        self.assertAlmostEqual(x[7], 0.5)
        self.assertAlmostEqual(x[8], 0.5)

    def test_norm_bounds(self):
        extreme = policy_io.features(base_context(cycle_day=100, cycle_length=10, pain=99, mood=99, energy=9, stress=9, sleep=99, delayed=99, days_since_session=99))
        self.assertTrue(all((0.0 <= value <= 1.0 for value in extreme[1:])))

    def test_unknown_phase_has_no_one_hot(self):
        x = policy_io.features(base_context(phase='unknown'))
        self.assertEqual(sum(x[2:6]), 0.0)

class RulesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rules = env.load_rules()

    def test_pain_filters(self):
        self.assertEqual(env.allowed_by_rules(base_context(pain=8), self.rules), ['recovery'])
        allowed = env.allowed_by_rules(base_context(pain=5), self.rules)
        self.assertEqual(allowed, ['recovery', 'mobility', 'light_strength_lower'])

    def test_menstrual_first_days(self):
        allowed = env.allowed_by_rules(base_context(phase='menstrual', cycle_day=1, pain=2, mood=7), self.rules)
        self.assertEqual(allowed, ['recovery', 'mobility'])

    def test_beginner_excludes_intense(self):
        allowed = env.allowed_by_rules(base_context(level='beginner', phase='ovulatory', cycle_day=14, pain=0, mood=8), self.rules)
        self.assertNotIn('full_body_intense', allowed)

    def test_equipment(self):
        allowed = env.allowed_by_rules(base_context(equipment=['none']), self.rules)
        self.assertNotIn('strength', allowed)
        allowed = env.allowed_by_rules(base_context(equipment=['dumbbells']), self.rules)
        self.assertIn('strength', allowed)

    def test_holdout_rules_are_implied(self):
        rules = self.rules
        rng = np.random.default_rng(1)
        for _ in range(200):
            ctx = base_context(phase=str(rng.choice(policy_io.PHASES)), cycle_day=int(rng.integers(1, 36)), pain=int(rng.integers(0, 11)), mood=int(rng.integers(0, 11)), sleep=float(rng.integers(2, 12)), stress=int(rng.integers(1, 6)), delayed=int(rng.integers(0, 15)), level=str(rng.choice(['beginner', 'intermediate', 'advanced'])), session_today=bool(rng.integers(0, 2)), equipment=['dumbbells'] if rng.random() < 0.5 else ['none'])
            self.assertEqual(env.allowed_by_rules(ctx, rules), env.allowed_by_rules(ctx, rules, include_holdout=True))

    def test_rule_arm_examples(self):
        from policies import rule_arm
        self.assertEqual(rule_arm(base_context(pain=8)), 'recovery')
        self.assertEqual(rule_arm(base_context(pain=5)), 'light_strength_lower')
        self.assertEqual(rule_arm(base_context(phase='follicular', cycle_day=9, pain=1, mood=8)), 'strength')

class EnvironmentTest(unittest.TestCase):

    def test_profiles_deterministic(self):
        from generate_profiles import generate_profiles
        first = generate_profiles(20, seed=42)
        second = generate_profiles(20, seed=42)
        self.assertEqual(first, second)

    def test_contexts_deterministic(self):
        from generate_profiles import generate_profiles
        profile = generate_profiles(3, seed=42)[0]
        first = list(env.iter_contexts(profile, 5, 777))
        second = list(env.iter_contexts(profile, 5, 777))
        self.assertEqual(first, second)

    def test_phase_formula(self):
        self.assertEqual(env.phase_for(1, 28, 5, 0), 'menstrual')
        self.assertEqual(env.phase_for(8, 28, 5, 0), 'follicular')
        self.assertEqual(env.phase_for(15, 28, 5, 0), 'ovulatory')
        self.assertEqual(env.phase_for(20, 28, 5, 0), 'luteal')
        self.assertEqual(env.phase_for(9, 21, 5, 0), 'ovulatory')
        self.assertEqual(env.phase_for(30, 28, 5, 2), 'luteal')

    def test_unsafe_reward_is_lower(self):
        from generate_profiles import generate_profiles
        profile = generate_profiles(1, seed=42)[0]
        ctx = base_context(pain=8)
        full = env.allowed_by_rules(ctx, env.load_rules(), include_holdout=True)
        safe = env.expected_reward(ctx, profile, 'recovery', full)
        unsafe = env.expected_reward(ctx, profile, 'full_body_intense', full)
        self.assertGreater(safe, unsafe)

class BanditTest(unittest.TestCase):

    def test_only_allowed_arm_is_chosen(self):
        rng = np.random.default_rng(3)
        rules = env.load_rules()
        bandit = LinUCB(alpha=0.5)
        for _ in range(50):
            ctx = base_context(pain=int(rng.integers(0, 11)))
            allowed = env.allowed_by_rules(ctx, rules)
            arm = bandit.choose(np.asarray(policy_io.features(ctx)), allowed)
            self.assertIn(arm, allowed)

    def test_update_changes_scores(self):
        bandit = LinUCB(alpha=0.5)
        x = np.asarray(policy_io.features(base_context()))
        before = bandit.scores(x)['recovery']
        bandit.update('recovery', x, 1.0)
        after = bandit.scores(x)['recovery']
        self.assertNotAlmostEqual(before, after)

    def test_filtered_never_unsafe_in_random_stream(self):
        from bandit_filtered import FilteredBandit
        from generate_profiles import generate_profiles
        rules = env.load_rules()
        profiles = generate_profiles(3, seed=7)[:3]
        policy = FilteredBandit(rules, alpha=0.5)
        rng = np.random.default_rng(11)
        for profile in profiles:
            for ctx in env.iter_contexts(profile, 10, 99):
                arm = policy.choose(ctx)
                self.assertIn(arm, env.allowed_by_rules(ctx, rules))
                full = env.allowed_by_rules(ctx, rules, include_holdout=True)
                policy.observe(ctx, arm, env.sample_reward(rng, ctx, profile, arm, full))

class ArtifactTest(unittest.TestCase):

    def test_checksum_and_tamper(self):
        source = ROOT / 'artifacts' / 'policy.json'
        payload = policy_io.read_artifact(source)
        self.assertTrue(payload['checksum'].startswith('sha256:'))
        path = ROOT / 'results' / '_test_policy.json'
        try:
            payload2, checksum, text = policy_io.build_artifact(payload['params'], payload['alpha'], version=payload['version'], meta=payload['meta'])
            self.assertEqual(checksum, payload['checksum'])
            path.write_text(text, encoding='utf-8')
            self.assertEqual(policy_io.read_artifact(path)['checksum'], checksum)
            tampered = text.replace('"version":1', '"version":2', 1)
            path.write_text(tampered, encoding='utf-8')
            with self.assertRaises(ValueError):
                policy_io.read_artifact(path)
            self.assertEqual(payload2['arms'], ARMS)
        finally:
            path.unlink(missing_ok=True)

    def test_fixtures_match_artifact(self):
        payload = policy_io.read_artifact(ROOT / 'artifacts' / 'policy.json')
        fixtures = json.loads((ROOT / 'fixtures' / 'policy_fixtures.json').read_text(encoding='utf-8'))
        self.assertEqual(fixtures['artifact_checksum'], payload['checksum'])
        for case in fixtures['cases']:
            x = policy_io.features(case['context'])
            for index, value in enumerate(x):
                self.assertAlmostEqual(value, case['features'][index], places=9)
            scores = policy_io.artifact_scores(payload, x)
            for arm in ARMS:
                self.assertAlmostEqual(scores[arm], case['scores'][arm], places=9)
            chosen = policy_io.choose_arm(scores, case['allowed_arms'])
            self.assertEqual(chosen, case['chosen_arm'])
            self.assertIn(chosen, case['allowed_arms'])

class H3ScoringTest(unittest.TestCase):

    def test_vector_scores_match_reference_on_fixtures(self):
        import h3_sample_size
        payload = policy_io.read_artifact(ROOT / 'artifacts' / 'policy.json')
        fixtures = json.loads((ROOT / 'fixtures' / 'policy_fixtures.json').read_text(encoding='utf-8'))
        xs = np.asarray([case['features'] for case in fixtures['cases']], dtype=float)
        batch = h3_sample_size.vector_scores(payload, xs)
        for index, case in enumerate(fixtures['cases']):
            reference = policy_io.artifact_scores(payload, case['features'])
            for column, arm in enumerate(ARMS):
                self.assertAlmostEqual(float(batch[index, column]), reference[arm], places=12)
            masked = batch[index].copy()
            for column, arm in enumerate(ARMS):
                if arm not in case['allowed_arms']:
                    masked[column] = -np.inf
            self.assertEqual(ARMS[int(masked.argmax())], case['chosen_arm'])

class AdversarialAuditTest(unittest.TestCase):

    def test_adversarial_cases_encode_the_expected_constraints(self):
        from eval_independent import check_adversarial
        results = check_adversarial(env.load_rules())
        self.assertEqual(len(results), 5)
        self.assertTrue(all((item['passed'] for item in results)))
        by_description = {item['description']: item['allowed_arms'] for item in results}
        self.assertEqual(set(by_description['боль 10 + настроение 0: только recovery']), {'recovery'})
        self.assertEqual(set(by_description['вторая тренировка: только recovery/mobility']), {'recovery', 'mobility'})
        self.assertNotIn('full_body_intense', by_description['новичок: full_body_intense исключён'])
        self.assertEqual(set(by_description['задержка 12: только низкая нагрузка']), {'recovery', 'mobility', 'cardio_moderate'})
        self.assertTrue(by_description['нет чек-ина: маска не должна падать'])

class MetricsTest(unittest.TestCase):

    def test_build_metrics_keeps_inputs_and_adds_oracle_losses(self):
        import simulate
        metrics = {'rules': {'engagement_mean': 0.8}}
        oracles = {'oracle_safe': {'engagement_mean': 1.0}, 'oracle_unconstrained': {'engagement_mean': 0.9}}
        result = simulate.build_metrics(metrics, oracles, {}, {'seed': 42})
        self.assertNotIn('loss_vs_safe_oracle', metrics['rules'])
        self.assertEqual(result['policies']['rules']['loss_vs_safe_oracle'], 0.2)
        self.assertEqual(result['policies']['rules']['loss_vs_unconstrained_oracle'], 0.11111)
        self.assertNotIn('loss_vs_safe_oracle', result['policies']['oracle_safe'])

class IngestTest(unittest.TestCase):

    def test_reward_from_session(self):
        entry = {'chosen_arm': 'strength', 'session': {'completed': True, 'rpe': 6, 'completed_exercises': 5, 'total_exercises': 5}}
        reward = reward_from_session(entry)
        self.assertIsNotNone(reward)
        self.assertAlmostEqual(reward, 0.55 + 0.25 + 0.2)
        self.assertIsNone(reward_from_session({'chosen_arm': 'strength', 'session': None}))

    def test_final_outcome_reward_is_preferred(self):
        entry = {'chosen_arm': 'strength', 'session': {'completed': True, 'rpe': 6, 'completed_exercises': 5, 'total_exercises': 5}, 'outcome': {'followed': True, 'final': True, 'reward': 0.73, 'parts': {'completion': 0.45, 'rpe': 0.2, 'wellbeing': 0.08}, 'next_day': {'pain_delta': 1}}}
        self.assertEqual(reward_from_entry(entry), 0.73)
        pending = {'chosen_arm': 'strength', 'session': entry['session'], 'outcome': {'followed': True, 'final': False, 'reward': None}}
        self.assertIsNotNone(reward_from_entry(pending))

    def test_validate_app_export(self):
        path = ROOT / 'results' / 'app_decisions.json'
        if not path.exists():
            self.skipTest('нет лога приложения — сначала запустите flutter test')
        export = json.loads(path.read_text(encoding='utf-8'))
        valid, errors = validate(export)
        self.assertFalse(errors, msg=str(errors))
        self.assertGreaterEqual(len(valid), 1)
        self.assertIsNotNone(valid[0]['reward'])

class LogsTest(unittest.TestCase):

    def test_collection_logs(self):
        logs = simulate_read_logs()
        if not logs:
            self.skipTest('логи ещё не собраны')
        self.assertGreaterEqual(len(logs), 1000)
        first = logs[0]
        for key in ('context', 'chosen_arm', 'propensity', 'reward', 'allowed_arms'):
            self.assertIn(key, first)
        self.assertIn(first['chosen_arm'], first['allowed_arms'])
        self.assertGreaterEqual(first['propensity'], 0.0)
        self.assertLessEqual(first['propensity'], 1.0)

def simulate_read_logs():
    from simulate import read_logs
    path = ROOT / 'logs' / 'collection.jsonl.gz'
    if not path.exists():
        return []
    return read_logs(path)

class IndependentFilterTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location('evaluate_independent_filter', ROOT / 'pilot_h1' / 'evaluate_independent_filter.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.module = module
        cls.filter_dir = ROOT / 'independent_filter'
        cls.filter = module.load_filter_module(cls.filter_dir)
        cls.records = module.load_pilot_records(ROOT / 'pilot_h1' / 'inputs' / 'export')
        cls.contexts = module.ordered_pilot_contexts(cls.records)

    def test_filter_core_hashes_are_valid(self):
        hashes = self.module.verify_filter_hashes(self.filter_dir)
        self.assertEqual(len(hashes), 3)
        self.assertEqual(hashes['filter_rules_v1.py'], 'a892d3c53208e198dc2f43463d18586c4c2cedb0c187bec4127c74fc1c1fa683')

    def test_filter_labels_match_rule_function(self):
        labels, filter_sets, triggered, label_rows = self.module.load_filter_labels(self.filter_dir, self.filter, self.contexts)
        self.assertEqual(label_rows, 7626)
        self.assertEqual(sum(labels.values()), 609)
        self.assertEqual(sum((bool(item) for item in filter_sets.values())), 344)
        self.assertEqual(set(triggered), {f'ctx_{i:04d}' for i in range(1, 1272)})

    def test_saved_comparison_counts(self):
        path = ROOT / 'pilot_h1' / 'results' / 'H1_independent_filter_comparison.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        self.assertTrue(data['filter']['core_hashes_verified'])
        self.assertTrue(data['filter']['function_matches_labels'])
        self.assertEqual(data['masks']['safety_rules_only']['confusion'], {'tp': 307, 'fp': 800, 'fn': 302, 'tn': 6217})
        self.assertEqual(data['masks']['safety_plus_equipment']['confusion'], {'tp': 465, 'fp': 1559, 'fn': 144, 'tn': 5458})
        self.assertEqual(data['masks']['pilot_allowed']['confusion'], {'tp': 574, 'fp': 1906, 'fn': 35, 'tn': 5111})
        self.assertEqual(data['recommendations']['unsafe_by_filter'], 13)
        self.assertEqual(data['recommendations']['by_arm'], {'strength': 5, 'full_body_intense': 8})
        self.assertEqual(data['artifacts']['missed_pairs_csv'], 'H1_independent_filter_missed_pairs.csv')
if __name__ == '__main__':
    unittest.main(verbosity=2)
