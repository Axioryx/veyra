import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import storage
from .evidence import read_bytes
from .investigation import Disposition

TASK = 'Classify the sufficiency of this archived defensive evidence. Cite record numbers.'


class SignalRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')
    record: int = Field(gt=0)
    source: int = Field(gt=0)
    signal: Literal['monitoring', 'corroboration', 'negative_control', 'external_indicator']
    event_seconds_before_cutoff: int = Field(ge=0)
    available_seconds_before_cutoff: int = Field(ge=0)

    @model_validator(mode='after')
    def chronology(self):
        if self.event_seconds_before_cutoff < self.available_seconds_before_cutoff:
            raise ValueError('Availability cannot precede the event.')
        return self


class Target(BaseModel):
    model_config = ConfigDict(extra='forbid')
    disposition: Disposition
    citations: list[int] = Field(max_length=96)


class Example(BaseModel):
    model_config = ConfigDict(extra='forbid')
    group: int = Field(gt=0)
    split: Literal['train', 'test']
    licence: Literal['CC0-1.0']
    evidence: list[SignalRecord] = Field(min_length=1, max_length=96)
    target: Target

    @model_validator(mode='after')
    def verify_citations(self):
        records = {item.record for item in self.evidence}
        cited = set(self.target.citations)
        if len(records) != len(self.evidence) or len(cited) != len(self.target.citations):
            raise ValueError('Evidence IDs and citations must be unique.')
        if not cited <= records or (not cited and self.target.disposition != 'insufficient_evidence'):
            raise ValueError('A reviewed answer must cite available evidence.')
        if self.target.disposition == 'corroborated' and len({
            item.source for item in self.evidence if item.record in cited
        }) < 2:
            raise ValueError('Corroboration requires independent source citations.')
        return self

    def messages(self) -> list[dict[str, str]]:
        return [
            {'role': 'system', 'content': TASK},
            {'role': 'user', 'content': json.dumps([row.model_dump() for row in self.evidence])},
            {'role': 'assistant', 'content': self.target.model_dump_json()},
        ]


def _examples(db):
    groups, seen = {}, set()
    for row in db.execute("SELECT id FROM investigations WHERE state = 'reviewed' ORDER BY id"):
        case = storage.investigation(db, row['id'])
        if any(item['licence'] != 'CC0-1.0' for item in case['evidence']):
            continue
        key = case['group_key']
        group = groups.setdefault(key, len(groups) + 1)
        partition = hashlib.sha256(key.encode()).digest()[0]
        cutoff = datetime.fromisoformat(case['cutoff'])
        sources, records, evidence = {}, {}, []
        for index, item in enumerate(case['evidence'], 1):
            records[str(item['id'])] = index
            evidence.append(SignalRecord(
                record=index,
                source=sources.setdefault(item['source'], len(sources) + 1),
                signal=item['signal'],
                event_seconds_before_cutoff=int((cutoff - datetime.fromisoformat(
                    item['event_at'])).total_seconds()),
                available_seconds_before_cutoff=int((cutoff - datetime.fromisoformat(
                    item['available_at'])).total_seconds()),
            ))
        fingerprint = tuple(item.model_dump_json() for item in evidence)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        review = case['review']
        yield Example(
            group=group, split='test' if partition < 52 else 'train', licence='CC0-1.0',
            evidence=evidence, target=Target(
                disposition=review['disposition'],
                citations=sorted(records[key] for key in review['evidence_ids']),
            ),
        )


def export(db, output: Path) -> int:
    examples = list(_examples(db))
    if not examples:
        raise ValueError('No eligible CC0, analyst-reviewed examples to export.')
    with output.open('x', encoding='utf-8', newline='\n') as file:
        for example in examples:
            file.write(json.dumps({**example.model_dump(), 'messages': example.messages()}) + '\n')
    return len(examples)


def validate(path: Path, *, training: bool = False) -> dict:
    groups, seen = {}, set()
    counts = {'train': 0, 'test': 0}
    for index, raw in enumerate(read_bytes(path).splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            messages = row.pop('messages')
            example = Example.model_validate(row)
            if messages != example.messages():
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError(f'Invalid sanitized dataset record at line {index}.') from None
        if groups.setdefault(example.group, example.split) != example.split:
            raise ValueError('A group is present in both train and test splits.')
        fingerprint = example.messages()[1]['content']
        if fingerprint in seen:
            raise ValueError('Duplicate input in dataset.')
        seen.add(fingerprint)
        counts[example.split] += 1
    if not any(counts.values()) or (training and not all(counts.values())):
        raise ValueError('Training validation requires nonempty train and test splits.' if training
                         else 'Dataset is empty.')
    return counts
