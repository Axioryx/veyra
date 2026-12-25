"""New synthetic dependency chains checked by the existing native x86 oracle."""

import json
from hashlib import sha256
from random import Random

from .bridge_contract import Case
from .curriculum import _signed, _trace
from .native_check import verify_examples

SEED = 72161
_RECIPES = {
    'train': (
        ('wrap-mix', ('add eax,ecx', 'xor ecx,edx', 'sub eax,ecx', 'shl eax,0x3')),
        ('sign-mask', ('sar ecx,0x3', 'and eax,0x7f', 'imul eax,ecx', 'or eax,edx')),
        ('lane-shift', ('xor edx,eax', 'shl ecx,0x1', 'sub edx,ecx', 'add eax,edx')),
        ('borrow-join', ('sub ecx,eax', 'imul edx,ecx', 'sar edx,0x2', 'xor eax,edx')),
    ),
    'validation': (
        ('and-join', ('and edx,ecx', 'imul eax,edx', 'xor eax,ecx', 'sub eax,edx')),
        ('shift-round', ('shl edx,0x5', 'or edx,ecx', 'sar eax,0x3', 'add eax,edx')),
    ),
    'holdout': (
        ('biased-difference', ('sub edx,eax', 'or eax,ecx', 'shl edx,0x7', 'xor eax,edx')),
        ('refold', ('sar edx,0x9', 'add ecx,edx', 'and ecx,eax', 'imul eax,ecx')),
    ),
}


def synthetic_cases() -> dict[str, list[Case]]:
    checks = []
    splits = {}
    for split, shapes in _RECIPES.items():
        cases = splits[split] = []
        for family, instructions in shapes:
            family = f'syn-{family}'
            rng = Random(f'{SEED}/{family}')
            for index, x in enumerate([-(2**31), -33, 0, 17, 2**31 - 1, rng.randint(400, 900)]):
                before = {'eax': rng.randint(-300, 300), 'ecx': x, 'edx': rng.randint(-100, 100)}
                vals = _trace(instructions, before)
                threshold = _signed(vals[-1] + (index % 3 - 1))
                writes = bool(index % 2)
                taken = vals[-1] < threshold
                given = {'instructions': list(instructions), 'before': before}
                branch = {'jump': 'jl', 'threshold': threshold, 'taken_writes': writes}
                clean = index % 3 == 0
                pos = (index + 1) % len(vals)
                trace = vals.copy()
                if not clean:
                    trace[pos] = _signed(trace[pos] ^ 4)
                base = [{'id': f'i{i}', 'kind': 'instruction', 'address': f'@{16 + i:x}', 'text': op}
                        for i, op in enumerate(instructions)]
                doc = '\n'.join(f'{e["address"]}: {e["text"]}' for e in base)
                for audit in (False, True):
                    view = ('audit-clean' if clean else 'audit-corrupt') if audit else 'intact'
                    digest = sha256(f'{family}/{x}/{view}'.encode()).hexdigest()[:12]
                    if audit:
                        question = {**given, 'trace': trace}
                        answer = {'first_error': None if clean else pos + 1,
                                  'correct_value': None if clean else vals[pos]}
                        listing = doc
                        evidence = [*base, {'id': 'proposal', 'kind': 'static',
                                            'text': f'Proposed post-instruction values: {trace}'}]
                        fields = [('first_error', 'trace_audit', answer['first_error'],
                                   ['proposal', *(e['id'] for e in base)]),
                                  ('correct_value', 'trace_audit', answer['correct_value'],
                                   ['proposal', *(e['id'] for e in base)] if clean else
                                   ['proposal', *(e['id'] for e in base[:pos + 1])])]
                    else:
                        question = {**given, 'branch': branch}
                        answer = {'values': vals, 'taken': taken, 'write': taken == writes}
                        rule = f'JL is taken on signed EAX < {threshold}; write when taken={writes}.'
                        jm = {'id': 'jump', 'kind': 'instruction', 'address': '@20',
                              'text': 'jl @21'}
                        evidence = [*base, jm, {'id': 'rule', 'kind': 'static', 'text': rule}]
                        listing = doc + f'\n@1f: cmp eax,{threshold}\n@20: jl @21'
                        fields = [(f'write-{i + 1}', 'register', value,
                                   [item['id'] for item in base[:i + 1]])
                                  for i, value in enumerate(vals)]
                        fields += [('taken', 'branch', taken, ['jump', 'rule']),
                                   ('write', 'outcome', taken == writes, ['jump', 'rule'])]
                    details = {**before, **({'proposed': trace} if audit else
                                            {'threshold': threshold, 'taken_writes': writes})}
                    cases.append(Case.model_validate({
                        'family': family, 'view': view,
                        'task': {'id': f'syn-{digest}', 'track': 'synthetic', 'architecture': 'x86-64',
                                 'inputs': [x], 'input_details': details, 'disassembly': listing,
                                 'evidence': evidence,
                                 'slots': [{'id': name, 'kind': kind} for name, kind, _, _ in fields]},
                        'reference': {'paths': [{'input': x, 'claims': [
                            {'slot': name, 'value': value, 'mode': 'inferred', 'citations': cite}
                            for name, _, value, cite in fields]}]},
                    }))
                    checks.append({'family': family, 'category': 'audit' if audit else 'sequence',
                                   'messages': [{'role': 'system', 'content': 'Native synthetic check'},
                                                {'role': 'user', 'content': json.dumps(question)},
                                                {'role': 'assistant', 'content': json.dumps(answer)}]})
    verify_examples(checks)
    return splits
