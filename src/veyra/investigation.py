from typing import Literal

from . import storage
from .llm import ModelConfig, analyze

Disposition = Literal[
    'verified', 'corroborated', 'suspected', 'insufficient_evidence', 'false_positive'
]


def evidence_view(case: dict) -> list[dict[str, str]]:
    sources = {}
    records = []
    for item in case['evidence']:
        source = sources.setdefault(item['source'], f'source-{len(sources) + 1}')
        records.append({
            'evidence_id': str(item['id']), 'source': source, 'signal': item['signal'],
            'event_at': item['event_at'], 'available_at': item['available_at'],
        })
    return records


def draft(db, ident: int, *, config: ModelConfig | None, transport=None) -> dict:
    case = storage.investigation(db, ident)
    if case['state'] != 'scoped':
        raise ValueError('Only scoped investigations can be drafted.')
    records = evidence_view(case)
    if config is None:
        payload = {
            'disposition': 'insufficient_evidence',
            'evidence_ids': [item['evidence_id'] for item in records],
            'summary': 'Archive records are present. Their meaning requires analyst review.',
        }
        backend = 'archive-replay'
    else:
        payload = analyze(config, evidence=records, transport=transport).model_dump(mode='json')
        backend = config.provider
    storage.transition(db, ident, 'scoped', 'draft', payload, backend)
    return payload


def review(db, ident: int, disposition: Disposition, evidence_ids: list[int]):
    case = storage.investigation(db, ident)
    allowed = {item['id'] for item in case['evidence']}
    unique = sorted(set(evidence_ids))
    if not set(unique) <= allowed:
        raise ValueError('A review cites evidence outside the frozen case scope.')
    if not unique and disposition != 'insufficient_evidence':
        raise ValueError('This disposition requires at least one scoped citation.')
    if disposition == 'corroborated':
        sources = {item['source'] for item in case['evidence'] if item['id'] in unique}
        if len(sources) < 2:
            raise ValueError('Corroboration requires citations from at least two sources.')
    payload = {'disposition': disposition, 'evidence_ids': [str(item) for item in unique]}
    storage.transition(db, ident, 'draft', 'reviewed', payload)
    return payload
