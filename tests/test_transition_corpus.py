import json

import pytest

from veyra.transition_corpus import _canonical, _examples, _verify_step


def _rows(seen):
    build = {
        'family': 'bits', 'optimization': 'o2', 'binary_sha256': '1' * 64,
        'disassembly': ('@10 <process_input>:\n@10: call @20 <transform_input>\n\n'
                        '@20 <transform_input>:\n@20: xor ecx,0xd\n@23: mov eax,ecx\n'
                        '@25: sub eax,0x7\n@28: ret\n\n@30 <should_report>:\n@30: cmp ecx,0xc'),
    }
    run = {'input': 6, 'taken': True, 'outcome': 'write',
           'steps': [['@20', 11], ['@23', 11], ['@25', 4], ['@28', 4]]}
    return [(json.loads(e.messages[1].content), json.loads(e.messages[2].content))
            for e in _examples(build, run, 0, seen)]


def test_transition_controls_do_not_reveal_future_steps():
    step, prefix, full, missing = _rows(set())
    assert step == ({'instruction': 'xor ecx,0xd', 'before': {'ecx': 6}}, {'value': 11})
    assert prefix[1] == {'values': [11, 11]}
    assert 'sub eax' not in prefix[0]['disassembly']
    assert full[1]['predictions'][0]['values'] == [11, 11, 4, 4]
    assert 'xor' not in missing[0]['disassembly']
    assert missing[1]['predictions'] == [{'values': [None], 'taken': None, 'write': None}]


def test_excludes_known_instruction_prompts_including_exhaustion():
    blocked = {_canonical({'instruction': 'xor ecx,0xd', 'before': {'ecx': 6}})}
    assert _rows(blocked)[0][1] == {'value': 4}
    blocked.add(_canonical({'instruction': 'sub eax,0x7', 'before': {'eax': 11}}))
    with pytest.raises(ValueError, match='distinct arithmetic'):
        _rows(blocked)


def test_corrupt_transition_rejected_even_if_return_matches():
    with pytest.raises(ValueError, match='disagrees'):
        _verify_step('and eax,0x7', {'eax': 19}, 19)
