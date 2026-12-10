import json


def report(case: dict) -> dict:
    value = case['value'].replace('.', '[.]').replace(':', '[:]')
    sources = {}
    timeline = [{
        'id': str(row['id']),
        'source': sources.setdefault(row['source'], f'source-{len(sources) + 1}'),
        'signal': row['signal'], 'event_at': row['event_at'], 'available_at': row['available_at'],
    } for row in case['evidence']]
    result = case['review'] or case['draft']
    conclusion = None if result is None else {
        'disposition': result['disposition'], 'evidence_ids': result['evidence_ids'],
    }
    return {
        'id': case['id'], 'state': case['state'], 'backend': case['backend'],
        'scope': {'kind': case['kind'], 'indicator': value, 'cutoff': case['cutoff']},
        'conclusion': conclusion, 'timeline': timeline, 'audit': case['audit'],
        'limitations': [
            'This report describes a local archive, not live infrastructure.',
            'An association does not confirm attribution, malware execution, or compromise.',
            'Citation checking establishes provenance, not the truth of a proposed conclusion.',
        ],
    }


def render(item: dict, output: str) -> str:
    if output == 'json':
        return json.dumps(item, indent=2)
    scope = item['scope']
    lines = [
        f"# Investigation {item['id']}", '',
        f"State: **{item['state']}** · Backend: **{item['backend'] or 'not run'}**", '',
        '## Scope', '', f"- Indicator ({scope['kind']}): `{scope['indicator']}`",
        f"- Evidence available at or before `{scope['cutoff']}`", '', '## Finding', '',
    ]
    if item['conclusion']:
        conclusion = item['conclusion']
        label = conclusion['disposition'].replace('_', ' ')
        citations = ', '.join(conclusion['evidence_ids']) or 'none'
        lines += [f'**{label}** — evidence IDs: {citations}']
    else:
        lines += ['No finding has been drafted.']
    lines += ['', '## Evidence timeline', '']
    for row in item['timeline']:
        lines.append(f"- `{row['id']}` `{row['source']}`: {row['signal']} at {row['event_at']}"
                     f" (available {row['available_at']})")
    lines += ['', '## Limitations', '', *(f'- {item}' for item in item['limitations'])]
    return '\n'.join(lines)


def yara_candidate(case: dict) -> dict:
    reviewed = case['review']
    if case['kind'] != 'sha256' or not reviewed or reviewed['disposition'] not in {
        'verified', 'corroborated',
    }:
        raise ValueError('YARA generation requires a reviewed SHA-256 finding.')
    digest = case['value']
    return {
        'status': 'candidate_not_validated',
        'evidence_ids': reviewed['evidence_ids'],
        'limitation': 'Exact file hash only. Changes to the file will evade this rule.',
        'rule': 'import "hash"\n\n'
                f'rule veyra_sha256_{digest[:16]} {{\n'
                f'    condition:\n        hash.sha256(0, filesize) == "{digest}"\n}}\n',
    }
