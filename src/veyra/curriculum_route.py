"""V9: route the long-chain arithmetic to the verifier instead of predicting it.

Same bounded arithmetic listings as :mod:`veyra.curriculum` (not executable input or
malware). The V8 diagnosis was that when the 4B shows its work it is self-consistent
(~1.0), so its remaining errors live in the *arithmetic inside the trace*
(``correct_writes`` 358/864), not the work->answer link. More CoT would only narrate the
same wrong sums more faithfully. V9 therefore stops training the model to be the calculator
on the family where it actually miscomputes -- the chained call graph -- and keeps the one
category where the model's job is comprehension, not arithmetic.

* ``calls`` / ``missing`` -- **routed.** The target is a *symbolic route*, not numbers: the
  model emits, per body, either ``{"regs": {register: source}}`` or ``null`` to abstain,
  where a source is ``"input"`` or ``"@first"``/``"@second"`` (a prior body's return). The
  verifier (:func:`veyra.curriculum._trace`) resolves every number. ``calls`` is the control
  (all three bodies present, so the model must bind first -> second -> caller correctly);
  ``missing`` hides one body, so the model must abstain on exactly the gap. Because the
  verifier refuses any body whose source is null, an *unsupported* guess is impossible by
  construction -- the only way to be wrong is to over-abstain or mis-bind.

* ``audit`` -- **kept as V8.** Locating ``first_error`` requires knowing the correct trace,
  so single-turn routing cannot relieve the model of that arithmetic; it would only remove
  the written trace that made V8 good at it (18/20). Audit therefore keeps the V8
  process-supervised target (numeric ``work`` then ``first_error`` / ``correct_value``) and
  stays the comprehension signal.

``arithmetic`` / ``registers`` / ``sequence`` / ``branch`` carry no routing or comprehension
decision the verifier cannot make (the whole listing and branch are given), so the product
dispatches them straight to the verifier; they are not model training rows here. V9 is its
own family and does not touch V6/V8 artifacts. Every target is derived deterministically
from the question and asserted to reconstruct the exact V6 answer, so nothing is fabricated.
"""

import json
from collections import Counter
from random import Random

from .behaviour_bench import _digest
from .curriculum import (
    _FAMILIES,
    MIX,
    SPLITS,
    _task,
    _trace,
)
from .curriculum_cot import SYSTEM as _V8_SYSTEM
from .curriculum_cot import _cot as _audit_work

VERSION = 9

ROUTED = ('calls', 'missing')  # Targets become symbolic routes; the verifier owns numbers.
MODEL = ('calls', 'missing', 'audit')  # Categories the small model is trained/scored on.

_CALL_ROUTE = (
    ' Do not compute return values. Instead route each body to the verifier: give '
    'route.first, route.second and route.caller, each either {"regs":{register:source}} or '
    'null to abstain. A source is "input", or "@first"/"@second" for a prior return. Route '
    'a body only when its evidence chain is intact; abstain (null) on the gap. The verifier '
    'computes the numbers; emit only the route.'
)
SYSTEM = {
    'calls': _V8_SYSTEM['calls'].split(' Before the answer')[0] + _CALL_ROUTE,
    'missing': _V8_SYSTEM['missing'].split(' Before the answer')[0] + _CALL_ROUTE,
    'audit': _V8_SYSTEM['audit'],
}

_CALLER_REGS = {'eax': '@second', 'edx': '@first', 'ecx': 'input'}


def _source(question, values, token):
    """Resolve a route register source to a concrete value, or None if not yet available."""
    if token == 'input':
        return question['input']
    if isinstance(token, str) and token.startswith('@'):
        return values.get(token[1:])
    raise ValueError(f'invalid route source {token!r}')


def resolve_calls(question, route):
    """Play the verifier: reduce a call route to the exact V6 ``{returns, result}``.

    A body is computed only when the question supplies it and every register source is
    non-null; otherwise it is null and nulls propagate downstream. This mirrors
    :func:`veyra.curriculum._calls` exactly, so a null-sourced (unsupported) route can never
    yield a number.
    """
    values: dict[str, int | None] = {}
    for key in ('first', 'second', 'caller'):
        step = route.get(key)
        body = question[key]
        if step is None or body is None:
            values[key] = None
            continue
        regs = {reg: _source(question, values, src) for reg, src in step['regs'].items()}
        values[key] = None if None in regs.values() else _trace(body, regs)[-1]
    return {'returns': [values['first'], values['second']], 'result': values['caller']}


def _call_route(question, answer):
    """Canonical ground-truth route: a body is routed iff its V6 answer slot is non-null."""
    a, b = answer['returns']
    target = {'route': {
        'first': None if a is None else {'regs': {'ecx': 'input'}},
        'second': None if b is None else {'regs': {'ecx': '@first'}},
        'caller': None if answer['result'] is None else {'regs': dict(_CALLER_REGS)},
    }}
    assert resolve_calls(question, target['route']) == answer
    return target


def v6_answer(category, question, target):
    """The V6 answer a model target reduces to: route resolved, or V8 work stripped."""
    if category in ROUTED:
        return resolve_calls(question, target['route'])
    return {key: value for key, value in target.items() if key != 'work'}


def _target(category, question, answer):
    if category in ROUTED:
        return _call_route(question, answer)
    work = _audit_work(category, question, answer)  # asserts work rebuilds the V6 answer
    return {'work': work, **answer}


def _json(data):
    return json.dumps(data, separators=(',', ':'))


def generate(split: str, seen: set[str]) -> list[dict]:
    """V9 rows: the V6 questions for :data:`MODEL`, routed (calls/missing) or V8 (audit).

    Iterates every V6 category in order so the RNG stream and ``seen`` exclusion stay
    byte-identical to V6/V8 (the questions are therefore the same frozen tasks); it only
    emits rows for :data:`MODEL`.
    """
    start, count, per_family = SPLITS[split]
    rows = []
    for number, family in enumerate(_FAMILIES[start:start + count]):
        rng = Random(f'veyra-6/{family.name}')  # Same stream as V6: identical questions.
        for category, quota in MIX.items():
            size = quota * per_family // 100
            for j in range(size):
                index = (number * size + j) % quota
                if category == 'arithmetic' and per_family == 20:
                    index = (index * 7) % quota
                for _ in range(64):
                    question, answer = _task(family, category, index, rng)
                    key = _digest(question)
                    if key not in seen:
                        break
                else:
                    raise ValueError('Cannot generate a unique curriculum task.')
                seen.add(key)
                if category not in MODEL:
                    continue
                target = _target(category, question, answer)
                rows.append({'family': family.name, 'category': category, 'messages': [
                    {'role': 'system', 'content': SYSTEM[category]},
                    {'role': 'user', 'content': _json(question)},
                    {'role': 'assistant', 'content': _json(target)},
                ]})
    Random('veyra-9/' + split).shuffle(rows)
    return rows


def describe(rows):
    return {'version': VERSION, 'rows': len(rows),
            'families': sorted({r['family'] for r in rows}),
            'categories': dict(sorted(Counter(r['category'] for r in rows).items()))}
