"""Produce a static, cited analyst report; score model explanations without trusting them."""

import json
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field

from .behaviour_bench import _Id, _load, _Row
from .branch_run import _complete_answer, _Prompts
from .branch_values import PathEvidence, verify_paths
from .llm import ModelConfig

_Finding = Literal['reaches_write_report', 'returns_without_write_report', 'unknown', 'observed_write']
_Basis = Literal['caller_path', 'helper_missing', 'unsupported_path', 'runtime_observation']
_INSTRUCTIONS = (
    'Explain each input using only its static evidence cards. Return the task id and two claims. '
    'Use reaches_write_report for a static write_report edge, returns_without_write_report for '
    'a caller return with no such edge, or unknown if blocked. A static edge is not an '
    'observed_write. Set basis to caller_path for a proven path, helper_missing for a missing '
    'helper, or unsupported_path for any other gap. Cite exactly the callee_return, caller_jump '
    'and terminal cards for caller_path, or the gap card alone for unknown. Copy their IDs from '
    'this input only. A callee_cmp card is not sufficient to explain the caller outcome. '
    'Return JSON only. Do not use tools.'
)
_SCOPE = (
    'Static analysis of the shown fixture disassembly for the listed concrete inputs. '
    'A reachable write_report edge is not an observed file write; no executable was run.'
)


class _Claim(_Row):
    input: int
    finding: _Finding
    basis: _Basis
    evidence_ids: list[_Id] = Field(min_length=1, max_length=4)


class _Explanation(_Row):
    id: _Id
    claims: list[_Claim] = Field(min_length=2, max_length=2)


def _finding(path: PathEvidence, number: int) -> dict:
    cards = []

    def add(kind: str, **fields: object) -> str:
        card_id = f'i{number}-e{len(cards) + 1}'
        cards.append({'id': card_id, 'kind': kind, **fields})
        return card_id

    if (site := path['comparison_site']) is not None:
        add('callee_cmp', comparison=site.comparison, jump=site.jump, mnemonic=site.mnemonic,
            operand=path['operand'], taken=path['taken'])
    ret_id = None
    if path['report_return'] is not None:
        ret_id = add('callee_return', address=path['report_ret_site'], eax=path['report_return'])
    if (caller := path['caller']) is not None and ret_id is not None:
        jump_id = add('caller_jump', test=caller.test, jump=caller.jump, mnemonic=caller.mnemonic,
                      taken=caller.taken)
        terminal_id = add('terminal', address=caller.terminal,
                          edge='write_report' if caller.reaches_write else 'ret')
        finding = 'reaches_write_report' if caller.reaches_write else 'returns_without_write_report'
        basis = 'caller_path'
        citations = [ret_id, jump_id, terminal_id]
    else:
        finding = 'unknown'
        basis = 'helper_missing' if path['status'] == 'helper_unavailable' else 'unsupported_path'
        if basis == 'helper_missing':
            reason = 'transform_input body unavailable'
        elif ret_id is not None:
            reason = 'the caller’s selected path could not be verified'
        else:
            reason = 'the should_report return could not be verified'
        citations = [add('gap', reason=reason)]
    return {'input': path['input'], 'finding': finding, 'basis': basis, 'evidence_ids': citations,
            'evidence': cards}


def _review(rows: list[dict], explanation: _Explanation) -> None:
    claims = {claim.input: claim for claim in explanation.claims}
    if len(claims) != len(explanation.claims) or claims.keys() != {row['input'] for row in rows}:
        for row in rows:
            row['model_explanation'] = {'status': 'invalid_input_coverage'}
        return
    for row in rows:
        claim = claims[row['input']]
        finding_ok = claim.finding == row['finding']
        basis_ok = claim.basis == row['basis']
        cites_ok = (len(claim.evidence_ids) == len(row['evidence_ids'])
                    and set(claim.evidence_ids) == set(row['evidence_ids']))
        row['model_explanation'] = {
            'status': 'accepted' if finding_ok and basis_ok and cites_ok else 'rejected',
            'finding_correct': finding_ok, 'basis_correct': basis_ok, 'citations_exact': cites_ok,
            'claim': claim.model_dump(mode='json'),
        }


async def build_branch_report(
    path: Path, config: ModelConfig | None = None, transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    """Build deterministic findings; optional LLM proposals can never change them."""
    if config is not None and config.provider != 'openai':
        raise ValueError('Branch explanations require a local OpenAI-compatible server.')
    prompts = _load(_Prompts, path, 'branch prompts')
    schema = _Explanation.model_json_schema() if config is not None else None
    tasks = []
    for task in prompts.tasks:
        rows = [_finding(evidence, i) for i, evidence in enumerate(
            verify_paths(task.disassembly, task.inputs), 1,
        )]
        tasks.append({'id': task.id, 'findings': rows})
        if config is None:
            continue
        payload = {'id': task.id, 'inputs': [{'input': row['input'], 'cards': row['evidence']}
                                           for row in rows]}
        try:
            explanation = await _complete_answer(
                config, _INSTRUCTIONS, task.id, json.dumps(payload), _Explanation, schema,
                transport, schema_name='veyra_branch_explanation',
            )
        except ValueError:
            for row in rows:
                row['model_explanation'] = {'status': 'unavailable'}
        else:
            if explanation.id == task.id:
                _review(rows, explanation)
            else:
                for row in rows:
                    row['model_explanation'] = {'status': 'invalid_task_id'}
    return {'challenge': prompts.challenge, 'scope': _SCOPE,
            'model': config.model if config is not None else None, 'tasks': tasks}


def _taken(value: bool | None) -> str:
    if value is None:
        return 'unknown'
    return 'taken' if value else 'not taken'


def _card_text(card: dict) -> str:
    match card['kind']:
        case 'callee_cmp':
            return (f"Callee CMP `{card['comparison']}` compares operand `{card['operand']}`; "
                    f"`{card['mnemonic']}` at `{card['jump']}` is {_taken(card['taken'])}.")
        case 'callee_return':
            return f"`should_report` returns EAX `{card['eax']}` at `{card['address']}`."
        case 'caller_jump':
            return (f"Caller tests EAX at `{card['test']}`; "
                    f"`{card['mnemonic']}` at `{card['jump']}` is {_taken(card['taken'])}.")
        case 'terminal':
            operation = 'reaches the `write_report` edge' if card['edge'] == 'write_report' else (
                'returns without reaching `write_report`'
            )
            return f"Selected caller path {operation} at `{card['address']}`."
        case 'gap':
            return f"Evidence gap: {card['reason']}."
        case _:
            raise ValueError('Unrecognized branch evidence card.')


def render_branch_report(report: dict) -> str:
    """Render verified claims and proof links, never raw model-authored prose."""
    lines = ['# Static branch investigation', '', report['scope'], '']
    if report['model'] is not None:
        lines.extend(['Model explanations are checked separately from deterministic findings.', ''])
    descriptions = {
        'reaches_write_report': 'Reaches `write_report`',
        'returns_without_write_report': 'Returns without reaching `write_report`',
        'unknown': 'Caller outcome unknown',
    }
    for task in report['tasks']:
        lines.extend([f"## {task['id']}", ''])
        for row in task['findings']:
            citations = ', '.join(f'`{card_id}`' for card_id in row['evidence_ids'])
            lines.append(f"### Input `{row['input']}` — {descriptions[row['finding']]}")
            lines.extend(['', f'Proof: {citations}', ''])
            lines.extend(f"- `{card['id']}` — {_card_text(card)}" for card in row['evidence'])
            if explanation := row.get('model_explanation'):
                status = explanation['status'].replace('_', ' ')
                lines.extend(['', f'Model explanation: **{status}**.'])
            lines.append('')
    return '\n'.join(lines)
