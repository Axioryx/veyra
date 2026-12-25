import pytest

from veyra.bridge_api_stubs import _RETURNS, _WRAPPERS, _path
from veyra.bridge_lab import _APIS, _ENTRY
from veyra.objdump_program import trace_contract_prefix


def _claims(wrapper, omitted, x):
    citations = {f: [f'fn.{f}'] for f in (_ENTRY, *_APIS) if f != _APIS[omitted]}
    intact = {x: wrapper.oracle(x)}
    witnesses = [{x: wrapper.oracle(x, omitted=omitted, replacement=value)} for value in _RETURNS]
    return {c.slot: c for c in _path(wrapper, omitted, x, intact, witnesses, citations, 'call').claims}


@pytest.mark.parametrize(('family', 'x', 'reach_mode', 'reach', 'handle_mode', 'handle', 'source'), [
    ('api-latch', 12, 'unknown', None, 'unknown', None, 'stub_open'),
    ('api-window', 6, 'inferred', True, 'unknown', None, 'stub_open'),
    ('api-window', -9, 'inferred', False, 'inferred', 'not-called', 'not-called'),
])
def test_close_execution_handle_value_and_producer_are_separate_claims(
    family, x, reach_mode, reach, handle_mode, handle, source,
):
    wrapper = next(w for w in _WRAPPERS if w.family == family)
    claims = _claims(wrapper, 0, x)
    assert (claims['close_executes'].mode, claims['close_executes'].value) == (reach_mode, reach)
    assert (claims['close_handle'].mode, claims['close_handle'].value) == (handle_mode, handle)
    assert claims['close_handle_source'].value == source
    assert claims['open_key'].mode == 'inferred'
    assert claims['open_result'].gap == 'body.stub_open'
    assert claims['open_result'].citations == ['call']


def test_opaque_final_can_leave_the_outcome_known_and_keeps_later_call_order():
    meter, sampler, *_ = _WRAPPERS
    steady = _claims(meter, 2, 8)
    assert steady['result'].value == 4 and steady['result'].mode == 'inferred'
    assert 'fn.stub_close' not in steady['result'].citations
    assert steady['close_result'].mode == 'unknown'
    sample = _claims(sampler, 1, 0)
    assert sample['close_result'].value == 32 and sample['result'].mode == 'unknown'
    assert sample['calls'].value == ['stub_open', 'stub_close', 'stub_take']


def test_saved_ebp_low_byte_controls_the_caller_branch_after_an_opaque_return():
    listing = '''10 <entry>:
10: push rbp
11: mov ebp,ecx
13: call 40 <stub_open>
18: test bpl,0x80
1c: js 28 <entry+0x18>
1e: mov eax,0x7
23: pop rbp
24: ret
28: mov eax,0x8
2d: pop rbp
2e: ret'''
    traces = trace_contract_prefix(listing, [0x101, 0x180, -1], output_words=0, opaque='stub_open')
    assert [row['result'] for row in traces] == [7, 8, 8]


def test_equal_witnesses_do_not_certify_an_opaque_return():
    wrapper = _WRAPPERS[0]
    x = 8
    row = wrapper.oracle(x, omitted=2, replacement=_RETURNS[0])
    with pytest.raises(ValueError, match='close_result: no native divergence'):
        _path(wrapper, 2, x, {x: wrapper.oracle(x)}, [{x: row}, {x: row}],
              {f: [f'fn.{f}'] for f in (_ENTRY, _APIS[0], _APIS[1])}, 'call')
