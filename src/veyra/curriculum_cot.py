"""V8: process-supervised variant of the V6 curriculum.

Same bounded arithmetic listings as :mod:`veyra.curriculum` (not executable input or
malware). V8 adds an ordered ``work`` trace *before* the answer fields, but only for the
categories whose answer hides a multi-step computation:

* ``calls`` / ``missing`` -- the answer is just the two returns and the final result, so
  the two helper bodies and the caller are computed with no intermediate tokens. This is
  the family with 4/80 complete sequences and 2/20 second-helper recoveries.
* ``audit`` -- the answer is first_error and correct_value, so the correct recomputed
  trace used to locate the disagreement is hidden. This is the 0/12 corruption family.

``registers`` and ``sequence`` already emit their per-write ``values`` list (stepwise by
construction, see ``curriculum_bench._Sequence``), and ``arithmetic`` is a single write,
so those keep the V6 target unchanged. The ``work`` is derived deterministically from the
question and asserted to reconstruct the exact V6 answer, so the reasoning is ground
truth, never fabricated. V8 is its own family: it does not touch the V6 artifacts.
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
from .curriculum import SYSTEM as _V6_SYSTEM

VERSION = 8

_COT = {'calls', 'missing', 'audit'}

_CALL_WORK = (
    ' Before the answer, give work: for first, second and caller the ordered signed '
    'value after each instruction, or null for a missing body and for any body whose '
    'input is null. Then the returns and result follow from the last value of each body.'
)
_AUDIT_WORK = (
    ' Before the answer, give work: the correct signed value after each instruction, in '
    'order. first_error is the one-based index of the first value that differs from the '
    'proposed trace and correct_value is the correct value there.'
)
SYSTEM = {**_V6_SYSTEM,
          'calls': _V6_SYSTEM['calls'] + _CALL_WORK,
          'missing': _V6_SYSTEM['missing'] + _CALL_WORK,
          'audit': _V6_SYSTEM['audit'] + _AUDIT_WORK}


def _cot(category, question, answer):
    """Return the work trace for a hidden-computation category, else None.

    Asserts the trace reconstructs the given V6 answer exactly.
    """
    if category in ('calls', 'missing'):
        x = question['input']
        first = None if question['first'] is None else _trace(question['first'], {'ecx': x})
        a = first[-1] if first else None
        second = (None if question['second'] is None or a is None
                  else _trace(question['second'], {'ecx': a}))
        b = second[-1] if second else None
        caller = (None if b is None
                  else _trace(question['caller'], {'eax': b, 'edx': a, 'ecx': x}))
        result = caller[-1] if caller else None
        assert answer['returns'] == [a, b] and answer['result'] == result
        return {'first': first, 'second': second, 'caller': caller}
    if category == 'audit':
        correct = _trace(question['instructions'], question['before'])
        first_error = correct_value = None
        for i, (got, want) in enumerate(zip(question['trace'], correct, strict=True)):
            if got != want:
                first_error, correct_value = i + 1, want
                break
        assert answer['first_error'] == first_error and answer['correct_value'] == correct_value
        return correct
    return None


def _json(data):
    return json.dumps(data, separators=(',', ':'))


def generate(split: str, seen: set[str]) -> list[dict]:
    """V8 rows: identical questions to V6; hidden-computation targets gain a work trace."""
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
                work = _cot(category, question, answer)
                target = {'work': work, **answer} if work is not None else answer
                rows.append({'family': family.name, 'category': category, 'messages': [
                    {'role': 'system', 'content': SYSTEM[category]},
                    {'role': 'user', 'content': _json(question)},
                    {'role': 'assistant', 'content': _json(target)},
                ]})
    Random('veyra-8/' + split).shuffle(rows)
    return rows


def describe(rows):
    return {'version': VERSION, 'rows': len(rows),
            'families': sorted({r['family'] for r in rows}),
            'categories': dict(sorted(Counter(r['category'] for r in rows).items()))}
