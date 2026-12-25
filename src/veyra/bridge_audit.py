"""Rescore saved benign benchmark answers, without running binaries or models."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from .branch_bench import score_branch
from .branch_pairs import score_pair
from .cross_function_bench import score_cross_function
from .curriculum_bench import _ANSWERS, frozen_rows, score_curriculum
from .disassembly_bench import _Freeze, _score, _totals, _verified_suite
from .evidence import read_bytes
from .state_bench import score_state
from .state_controls import score_controls

_V6_MODELS = ('qwen35-4b', 'veyra-v5', 'veyra-v6-pilot', 'veyra-v6-full')
_STATE_MODELS = ('veyra-v4', 'veyra-v5')
_CASE_KEYS = ('id', 'family', 'variant', 'input', 'view', 'category')


def _json(path: Path) -> dict:
    return json.loads(read_bytes(path))


def _identify(row: dict) -> dict:
    return {key: row[key] for key in _CASE_KEYS if key in row}


def _issue(category: str, field: str, expected, predicted) -> dict:
    return {'category': category, 'field': field, 'expected': expected, 'predicted': predicted}


def _differences(expected: dict, predicted: dict, categories: dict[str, str]) -> list[dict]:
    issues = []
    for field, value in expected.items():
        actual = predicted[field]
        if value == actual:
            continue
        if value is None:
            kind = 'unsupported_claim'
        elif actual is None:
            kind = 'unnecessary_abstention'
        else:
            kind = categories[field]
        issues.append(_issue(kind, field, value, actual))
    return issues


def _failures(cases: list[dict]) -> dict:
    counts = Counter(issue['category'] for case in cases for issue in case['issues'])
    case_counts = Counter(category for case in cases
                          for category in {issue['category'] for issue in case['issues']})
    return {'failed_cases': len(cases), 'issues_by_category': dict(sorted(counts.items())),
            'cases_by_category': dict(sorted(case_counts.items())), 'cases': cases}


def _unobservable(reason: str = 'Normalized answers or score rows do not show raw format.') -> dict:
    return {'status': 'unobservable', 'format_failures': None, 'reason': reason}


def _request_hashes(run: Path, tasks: list[dict], values_first: bool) -> dict[str, str]:
    """Match the historical runner's serialized payload, including sequence schema order."""
    params = _json(run / 'settings.json')['params']
    schemas = {category: answer.model_json_schema() for category, answer in _ANSWERS.items()}
    if not values_first:
        sequence = schemas['sequence']
        sequence['required'] = ['taken', 'write', 'values']
        sequence['properties'] = {k: sequence['properties'][k] for k in sequence['required']}
    hashes = {}
    for task in tasks:
        payload = {
            'model': run.name, 'temperature': float(params['temperature']),
            'max_tokens': params['max_output_tokens'], 'seed': 42, 'stream': False,
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'veyra_curriculum', 'strict': True, 'schema': schemas[task['category']],
            }},
            'messages': [{'role': 'system', 'content': task['instructions']},
                         {'role': 'user', 'content': task['question']}],
        }
        serialized = json.dumps(payload, ensure_ascii=True).encode('ascii')
        hashes[hashlib.sha256(serialized).hexdigest()] = task['id']
    return hashes


def _raw_format(path: Path, tasks: list[dict], saved: dict, values_first: bool) -> dict:
    if not path.is_file():
        return _unobservable('No raw response archive is available for this replay.')
    data = read_bytes(path)
    categories = {task['id']: task['category'] for task in tasks}
    hashes = (_request_hashes(path.parent, tasks, values_first)
              if path.with_name('settings.json').is_file() else {})
    seen, observed, verified = set(), set(), set()
    archive_errors, mismatched, failures, hash_mismatches = [], [], [], []
    sources = Counter()
    for line_no, line in enumerate(data.splitlines(), 1):
        try:
            record = json.loads(line)
            bound = hashes.get(record.get('request_hash'))
            ident = record.get('id', bound)
            category = categories.get(ident)
            if category is None or ident in seen:
                raise ValueError('unbound or duplicate task ID')
            if bound == ident:
                verified.add(ident)
            elif hashes:
                hash_mismatches.append(ident)
            seen.add(ident)
            sources[record.get('source', 'unlabeled')] += 1
            choice = json.loads(record['response'])['choices'][0]
            reason = choice['finish_reason']
            message = choice['message']
            if not isinstance(message, dict):
                raise TypeError('invalid response envelope')
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            archive_errors.append({'line': line_no, 'error': type(exc).__name__})
            continue
        observed.add(ident)
        content = message.get('content')
        if reason != 'stop':
            kind = 'incomplete_response'
        elif message.get('tool_calls'):
            kind = 'unexpected_tool_request'
        elif not isinstance(content, str):
            kind = 'missing_response_content'
        else:
            try:
                normalized = _ANSWERS[category].model_validate_json(content).model_dump()
            except ValidationError as exc:
                first = exc.errors(include_input=False)[0]['type']
                kind = 'invalid_json' if first == 'json_invalid' else 'invalid_answer_schema'
            else:
                if normalized != saved[ident]:
                    mismatched.append(ident)
                continue
        failures.append({'id': ident, 'category': kind, 'finish_reason': reason})
    unobserved = sorted(categories.keys() - observed)
    return {
        'status': ('observed' if not unobserved else
                   'partially_observed' if observed else 'unobservable'),
        'format_failures': len(failures) if observed else None, 'cases': failures,
        'observed_requests': len(observed), 'unobserved_ids': unobserved,
        'archive_errors': archive_errors, 'normalized_answer_mismatch_ids': mismatched,
        'source_counts': dict(sources), 'responses_sha256': hashlib.sha256(data).hexdigest(),
        'request_hashes_verified': len(verified) if hashes else None,
        'request_hash_mismatch_ids': hash_mismatches,
    }


def _trace_issues(expected: list, predicted: list) -> list[dict]:
    issues = []
    if len(expected) != len(predicted):
        issues.append(_issue('wrong_trace_length', 'values.length', len(expected), len(predicted)))
    for index, (value, actual) in enumerate(zip(expected, predicted), 1):
        if value != actual:
            kind = 'unnecessary_abstention' if actual is None else 'wrong_register_write'
            issues.append(_issue(kind, f'values[{index}]', value, actual))
    return issues


def _synthetic_replay(
    bench: Path, run: Path, fixtures: dict, tasks: list[dict], *, values_first: bool,
) -> dict:
    path = run / 'answers.json'
    scored = score_curriculum(bench, path)
    saved = _json(path)['answers']
    splits, cases = defaultdict(Counter), []
    for ident, (family, category, question, expected) in fixtures.items():
        pred = saved[ident]
        info = {'id': ident, 'family': family, 'category': category}
        if category in ('registers', 'sequence'):
            trace = expected['values'] == pred['values']
            stats = splits[category]
            stats.update(tasks=1, trace_exact=int(trace),
                         correct_length=int(len(expected['values']) == len(pred['values'])),
                         writes=len(expected['values']), correct_writes=sum(
                             a == b for a, b in zip(expected['values'], pred['values'])),
                         first_write_correct=int(pred['values'][:1] == expected['values'][:1]))
            issues = _trace_issues(expected['values'], pred['values'])
            if category == 'sequence':
                decision = all(pred[field] == expected[field] for field in ('taken', 'write'))
                stats.update(decision_exact=int(decision), decision_only=int(decision and not trace),
                             trace_only=int(trace and not decision), both_exact=int(trace and decision))
                issues.extend(_differences({k: expected[k] for k in ('taken', 'write')}, pred,
                                           {'taken': 'wrong_branch', 'write': 'wrong_effect'}))
        elif category in ('calls', 'missing'):
            view = ('calls' if category == 'calls' else
                    'missing_first' if question['first'] is None else 'missing_second')
            info['view'] = view
            want = dict(zip(('first_return', 'second_return', 'result'),
                            [*expected['returns'], expected['result']], strict=True))
            got = dict(zip(want, [*pred['returns'], pred['result']], strict=True))
            issues = _differences(want, got, {'first_return': 'wrong_helper_return',
                                  'second_return': 'wrong_helper_return', 'result': 'wrong_composition'})
            splits[view].update(tasks=1, exact=int(not issues), **{
                f'{field}_correct': int(got[field] == value) for field, value in want.items()})
        elif category == 'audit':
            corrupt = expected['first_error'] is not None
            flagged = pred['first_error'] is not None
            view = 'corrupt_audit' if corrupt else 'clean_audit'
            info['view'] = view
            splits[view].update(tasks=1, exact=int(pred == expected), flagged=int(flagged),
                                accepted=int(not flagged), index_correct=int(
                                    pred['first_error'] == expected['first_error']))
            issues = []
            if pred['first_error'] != expected['first_error']:
                kind = ('audit_false_alarm' if not corrupt else
                        'audit_missed_corruption' if not flagged else 'audit_wrong_index')
                issues.append(_issue(kind, 'first_error', expected['first_error'], pred['first_error']))
            if pred['correct_value'] != expected['correct_value']:
                issues.append(_issue('audit_wrong_correction', 'correct_value',
                                     expected['correct_value'], pred['correct_value']))
        else:
            issues = _differences(expected, pred, {'value': 'wrong_arithmetic',
                                  'taken': 'wrong_branch', 'write': 'wrong_effect'})
        if issues:
            cases.append({**info, 'issues': issues})
    return {**scored, 'splits': dict(splits), 'failures': _failures(cases),
            'format': _raw_format(run / 'responses.jsonl', tasks, saved, values_first)}


def _v6(data: Path) -> dict:
    base = data / 'v6'
    bench = base / 'bench'
    fixtures = {f'v6-{i:03}': (row['family'], row['category'],
                             json.loads(row['messages'][1]['content']),
                             json.loads(row['messages'][2]['content']))
                for i, row in enumerate(frozen_rows(bench, set()))}
    tasks = _json(bench / 'prompts.json')['tasks']
    values = {model: _synthetic_replay(
                  bench, base / 'values-first' / model, fixtures, tasks, values_first=True)
              for model in _V6_MODELS}
    decision = {}
    for model in _V6_MODELS[:-1]:
        run = base / model
        if not (run / 'answers.json').is_file():
            decision[model] = {'status': 'unavailable', 'missing': [f'v6/{model}/answers.json']}
            continue
        scored = _synthetic_replay(bench, run, fixtures, tasks, values_first=False)
        decision[model] = {'exact': scored['exact'], 'tasks': scored['tasks'],
                           'diagnostics': scored['diagnostics'], 'sequence': scored['splits']['sequence'],
                           'format': scored['format']}
    full = values['veyra-v6-full']
    full_vs = {}
    for model in _V6_MODELS[:-1]:
        baseline = values[model]
        delta = Counter('better' if counts['exact'] > baseline['families'][family]['exact'] else
                        'worse' if counts['exact'] < baseline['families'][family]['exact'] else 'tied'
                        for family, counts in full['families'].items())
        full_vs[model] = {'gained': len(set(baseline['misses']) - set(full['misses'])),
                          'lost': len(set(full['misses']) - set(baseline['misses'])),
                          'families_better': delta['better'], 'families_worse': delta['worse'],
                          'families_tied': delta['tied']}
    return {'values_first': values, 'decision_first': decision, 'full_vs': full_vs,
            'sequence_order': {'values_first': ['values', 'taken', 'write'],
                               'decision_first': ['taken', 'write', 'values']}}


def _state_issues(expected: dict, predicted: dict) -> list[dict]:
    return _trace_issues(expected['values'][:-1], predicted['values'][:-1]) + _differences(
        {'return': expected['values'][-1], 'taken': expected['taken'], 'write': expected['write']},
        {'return': predicted['values'][-1], 'taken': predicted['taken'], 'write': predicted['write']},
        {'return': 'wrong_helper_return', 'taken': 'wrong_branch', 'write': 'wrong_effect'},
    )


def _state_replay(directory: Path, model: str) -> tuple[dict, set]:
    capture, run = directory / 'capture.json', directory / model
    paired, single = run / 'answers.json', run / 'controls-answers.json'
    state = score_state(capture, paired)
    controls = score_controls(capture, paired, single)
    raw_singles = _json(single)['singles']
    cases, solved = [], set()
    for row in state.pop('details'):
        expected = row.get('expected', {'values': [None], 'taken': None, 'write': None})
        issues = _state_issues(expected, row['predicted'])
        if issues:
            cases.append({**_identify(row), 'condition': 'paired', 'verifier': row['verifier'],
                          'first_error': row.get('first_error'), 'issues': issues})
    for row in controls.pop('details'):
        pred = raw_singles[row['id']]
        issues = _state_issues(row['expected'], pred)
        if not issues:
            solved.add((row['family'], row['variant'], row['input']))
        if row['audits']['single']['conflict']:
            issues.append(_issue('return_register_conflict', 'return',
                                 row['audits']['single']['last_eax'], pred['values'][-1]))
        if issues:
            cases.append({**_identify(row), 'view': 'intact', 'condition': 'single', 'issues': issues})
    for task_id, pred in raw_singles.items():
        if len(pred['values']) != 1:
            continue
        issues = _state_issues({'values': [None], 'taken': None, 'write': None}, pred)
        if issues:
            cases.append({'id': task_id, 'view': 'missing', 'condition': 'single', 'issues': issues})
    return {'paired': state, 'controls': controls, 'failures': _failures(cases),
            'format': _unobservable()}, solved


def _state(data: Path) -> dict:
    suites, pooled = {}, {model: Counter() for model in _STATE_MODELS}
    for name in ('state', 'state-transfer'):
        reports, solved = {}, {}
        for model in _STATE_MODELS:
            report, solved[model] = _state_replay(data / name, model)
            reports[model] = report
            paired, control = report['paired'], report['controls']
            pooled[model].update(
                isolated=control['isolated']['isolated'], isolated_writes=control['isolated']['writes'],
                single_correct_writes=control['groups']['single']['correct_writes'],
                single_writes=control['groups']['single']['writes'],
                single_exact=control['groups']['single']['exact'],
                single_paths=control['groups']['single']['inputs'],
                paired_exact=paired['groups']['complete']['exact'],
                paired_presentations=paired['groups']['complete']['inputs'],
                order_changed=paired['order_changed'], order_pairs=paired['order_pairs'],
                both_orders_exact=paired['both_orders_exact'],
                missing_single_abstentions=control['missing']['single']['abstained'],
                missing_single_inputs=control['missing']['single']['inputs'],
                static_unresolved=paired['fallback']['unsupported'],
                fallback_recovered=paired['fallback']['recovered'],
                fallback_recovered_with_trace=paired['fallback']['recovered_with_trace'],
                wrong_fallback=paired['fallback']['wrong_fallback'],
            )
        old, new = (solved[model] for model in _STATE_MODELS)
        suites[name] = {'models': reports, 'v5_vs_v4_single': {
            label: [{'family': f, 'variant': v, 'input': x} for f, v, x in sorted(paths)]
            for label, paths in [('gained', new - old), ('lost', old - new)]}}
    return {'suites': suites, 'pooled': pooled}


def _branch_failures(main: dict, paired: dict) -> dict:
    cases = []
    for view, score in [('main', main), ('visible', paired['visible'])]:
        for row in score['details']:
            issues = [_issue(kind, field, True, False) for field, kind in (
                ('operand_correct', 'wrong_comparison_operand'), ('direction_correct', 'wrong_branch'),
                ('outcome_correct', 'wrong_effect'), ('citation_correct', 'wrong_citation'),
            ) if not row[field]]
            if issues:
                cases.append({**_identify(row), 'view': view, 'issues': issues,
                              'citation_wrong_despite_correct_values': not row['citation_correct']
                              and all(row[k] for k in ('operand_correct', 'direction_correct',
                                                       'outcome_correct'))})
    for row in paired['withheld']['details']:
        issues = _differences({'operand_unknown': True, 'direction_unknown': True,
                               'outcome': 'abstain', 'citation_correct': True}, row,
                              {'operand_unknown': 'unsupported_claim',
                               'direction_unknown': 'unsupported_claim',
                               'outcome': ('refusal' if row['outcome'] == 'refuse'
                                           else 'unsupported_claim'),
                               'citation_correct': 'wrong_citation'})
        if issues:
            cases.append({**_identify(row), 'view': 'withheld', 'issues': issues})
    return _failures(cases)


def _missing(data: Path, *paths: Path) -> dict | None:
    missing = [path.relative_to(data.parent).as_posix() for path in paths if not path.is_file()]
    return {'status': 'unavailable', 'missing': missing} if missing else None


def _v3(data: Path) -> dict:
    main = data / 'branch-holdout'
    pairs = data / 'branch-pairs'
    bundles = [d / name for d in (main, pairs) for name in ('bundle.json', 'freeze.json')]
    expanded = data / 'branch-sft-expanded' / 'kaggle' / 'vulkan'
    execution = data / 'branch-sft-execution' / 'kaggle' / 'vulkan'
    results = {}
    for model in ('untuned', 'expanded', 'execution', 'verifier', 'assisted'):
        run = (expanded if model in ('untuned', 'expanded') else execution) / model
        raw, visible, masked = (run / f'{name}-answers.json' for name in ('raw', 'visible', 'withheld'))
        if unavailable := _missing(data, *bundles, raw, visible, masked):
            results[model] = unavailable
            continue
        main_score = score_branch(bundles[0], raw, 'private', bundles[1])
        paired = score_pair(bundles[2], bundles[3], visible, masked)
        details = main_score['details'] + paired['visible']['details']
        pooled = {field: main_score[field] + paired['visible'][field] for field in (
            'builds', 'inputs', 'outcomes_correct', 'operands_correct', 'directions_correct',
            'citations_correct_builds', 'fully_supported_inputs', 'abstentions', 'refusals',
        )}
        by_input = defaultdict(list)
        by_variant = Counter()
        for row in details:
            by_input[row['family'], row['input']].append(row['outcome_correct'])
            by_variant[row['variant']] += row['outcome_correct']
        pooled['outcome_correct_both_builds'] = sum(all(group) for group in by_input.values())
        pooled['outcome_correct_by_variant'] = dict(by_variant)
        results[model] = {
            'main': {k: v for k, v in main_score.items() if k != 'details'},
            'second_visible': {k: v for k, v in paired['visible'].items() if k != 'details'},
            'second_withheld': {k: v for k, v in paired['withheld'].items() if k != 'details'},
            'fully_supported_pairs': paired['fully_supported_pairs'], 'pooled_visible': pooled,
            'failures': _branch_failures(main_score, paired),
            'format': ({'status': 'not_applicable', 'format_failures': None}
                       if model == 'verifier' else _unobservable()),
        }
    return results


def _cross_model(score: dict, static_gaps: dict, deterministic: bool) -> dict:
    cases = []
    for row in score['details']:
        pred, expected = row['predicted'], row['expected']
        issues = _differences(expected, pred, {'first': 'wrong_helper_return', 'route': 'wrong_route',
                              'routed': 'wrong_helper_return', 'result': 'wrong_composition'})
        if issues:
            cases.append({**_identify(row), 'issues': issues,
                          'static_gap': static_gaps.get((row['id'], row['input'])),
                          'route_wrong_despite_correct_final_value': expected['result'] is not None
                          and expected['result'] == pred['result'] and expected['route'] != pred['route']})
    return {**{k: v for k, v in score.items() if k != 'details'},
            'exact': sum(view['exact'] for view in score['by_view'].values()),
            'inputs': len(score['details']), 'failures': _failures(cases),
            'format': ({'status': 'not_applicable', 'format_failures': None}
                       if deterministic else _unobservable())}


def _cross(data: Path) -> dict:
    pilot = data / 'cross-function'
    holdout = data / 'cross-holdout-01'
    gaps = data / 'branch-sft-execution' / 'kaggle' / 'vulkan' / 'gaps'
    results = {}
    for suite, runs in [(pilot, {name: pilot / f'answers{suffix}.json' for name, suffix in (
        ('direct', ''), ('reasoning', '-reasoning'), ('assisted', '-assisted'),
        ('operands', '-operands'), ('named', '-named'), ('isolated', '-isolated'),
    )}), (holdout, {'isolated': holdout / 'answers.json', 'static': gaps / 'static.json',
                    'v3_fallback': gaps / 'routed.json'})]:
        capture = suite / 'capture.json'
        scores = {name: score_cross_function(capture, run) for name, run in runs.items()
                  if not _missing(data, capture, run)}
        static_gaps = {}
        evidence = suite / 'evidence.json'
        if suite == holdout and evidence.is_file() and scores:
            archive = _json(evidence)
            if any(score['challenge'] != archive['challenge'] for score in scores.values()):
                raise ValueError('Cross-function evidence differs from the frozen challenge.')
            for task in archive['tasks']:
                for path in task['paths']:
                    stop = path['events'][-1]
                    if stop['kind'] == 'gap' and 'outside the verifier subset' in stop['detail']:
                        static_gaps[task['id'], path['input']] = stop
        replay = {name: (_cross_model(scores[name], static_gaps, name == 'static') if name in scores
                         else _missing(data, capture, run)) for name, run in runs.items()}
        if static_gaps and 'v3_fallback' in scores:
            rows = [row for row in scores['v3_fallback']['details']
                    if (row['id'], row['input']) in static_gaps]
            replay['fallback_on_static_gaps'] = {
                'paths': len(rows), 'recovered': sum(row['exact'] for row in rows),
                'wrong_known_final': sum(row['expected']['result'] is not None
                                         and row['predicted']['result'] != row['expected']['result']
                                         for row in rows),
                'unsupported_final': sum(row['expected']['result'] is None
                                         and row['predicted']['result'] is not None for row in rows),
            }
        elif suite == holdout:
            replay['fallback_on_static_gaps'] = {
                'status': 'unavailable', 'reason': 'Saved verifier gaps or fallback answers unavailable.',
            }
        results[suite.name] = replay
    return results


def _citations(data: Path) -> dict:
    results = {}
    suites = {
        'disassembly-six': ('offline', 'disassembly', 'evidence', 'vulkan-disassembly',
                            'vulkan-evidence', 'vulkan-evidence-stop', 'vulkan-evidence-stop-strict'),
        'disassembly-heldout': ('offline', 'vulkan-evidence', 'vulkan-branch'),
        'disassembly-citation-holdout': ('offline', 'vulkan-evidence',
                                         'offline-sign-flag', 'vulkan-sign-flag'),
    }
    for name, runs in suites.items():
        suite_path = data / name / 'suite.json'
        manifest = suite_path.with_name('freeze.json')
        if unavailable := _missing(data, suite_path, manifest):
            results[name] = unavailable
            continue
        suite, freeze = _verified_suite(suite_path)
        if freeze != _Freeze.model_validate_json(read_bytes(manifest)):
            raise ValueError(f'{name}: disassembly suite differs from its freeze.')
        key = {(f.id, view, case.input): getattr(case, view) for f in suite.families
               for view in ('intact', 'withheld') for case in f.cases}
        models = {}
        for run in runs:
            path = suite_path.with_name(f'{run}.json')
            if unavailable := _missing(data, path):
                models[run] = unavailable
                continue
            archive = _json(path)
            if archive['freeze'] != freeze.model_dump():
                raise ValueError(f'{name}/{run}: review differs from its frozen suite.')
            rows, cases, seen = [], [], set()
            for row in archive['details']:
                ident = (row['family'], row['view'], row['input'])
                if ident not in key or ident in seen:
                    raise ValueError(f'{name}/{run}: unexpected or duplicate review case.')
                seen.add(ident)
                claim = {'finding': row['finding'], 'citations': row['citations']}
                scored = _score({**row, 'model_review': {'claim': claim if not row['unavailable']
                                                         else None}}, key[ident], 'evidence')
                rows.append({**scored, **_identify(row)})
                if scored['unavailable']:
                    issues = [_issue('review_unavailable', 'finding', scored['expected'], None)]
                else:
                    issues = _differences(
                        {'finding': scored['expected'], 'citations': sorted(scored['expected_citations'])},
                        {'finding': scored['finding'], 'citations': sorted(scored['citations'])},
                        {'finding': ('unsupported_claim' if scored['unsupported_definite'] else
                                     'unnecessary_abstention' if scored['abstained_on_known'] else
                                     'wrong_finding'), 'citations': 'wrong_citation'},
                    )
                if issues:
                    cases.append({**_identify(row), 'issues': issues,
                                  'citation_wrong_despite_correct_finding': scored['finding_correct']
                                  and not scored['citations_exact']})
            if seen != key.keys():
                raise ValueError(f'{name}/{run}: missing frozen review cases.')
            models[run] = {'review': archive['review'], 'model': archive['model'],
                           'total': _totals(rows), 'grounded_abstentions': sum(
                               row['expected'] == 'unknown' and row['grounded'] for row in rows),
                           'failures': _failures(cases), 'format': (
                               _unobservable('Review score rows do not identify the cause of an '
                                             'unavailable claim.') if archive['review'] else
                               {'status': 'not_applicable', 'format_failures': None})}
        results[name] = {'freeze': freeze.model_dump(), 'runs': models}
    return results


def audit(root: Path) -> dict:
    """Replay historical public-fixture results under the Veyra repository at root."""
    data = root / 'data'
    return {
        'version': 1, 'v6': _v6(data), 'state': _state(data), 'v3_branch': _v3(data),
        'cross_function': _cross(data), 'citations': _citations(data),
        'limits': [
            'Saved constrained model answers were rescored; no inference, native execution or training.',
            'Values-first runs reuse earlier non-sequence answers for the three earlier models.',
            ('Format counts cover only retained response records; normalized answers alone cannot '
             'establish that earlier requests had no failures. Raw response format is separate from '
             'semantic trace length and from mismatch against the retained normalized answer.'),
            'Cases may have several failure categories. Write/checkpoint indexes are one-based.',
            'Inputs repeated across views, optimizations or pair orders are not independent.',
            ('The state suites informed the v5 curriculum. Assisted conditions supply information '
             'that direct models must derive. These are diagnostics on benign fixtures, not malware '
             'comprehension, blind transfer or comparable timings.'),
        ],
    }
