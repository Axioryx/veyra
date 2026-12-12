"""Replay frozen benign disassembly cases against independently observed labels."""

import hashlib
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from .behaviour_bench import _Digest, _digest, _Id, _load, _Row
from .disassembly_report import (
    ReviewMode,
    _Address,
    _Finding,
    _Input,
    build_disassembly_report,
)
from .evidence import read_bytes
from .llm import ModelConfig

_AsmName = Annotated[str, StringConstraints(pattern=r'^[a-z0-9][a-z0-9_-]{0,63}\.asm$')]


class _Label(_Row):
    finding: _Finding
    citations: list[_Address] = Field(min_length=1, max_length=2)

    @model_validator(mode='after')
    def check_citations(self):
        if len(set(self.citations)) != len(self.citations) or (
            self.finding == 'unknown' and len(self.citations) != 1
        ):
            raise ValueError('Supply unique citations; unresolved cases use one gap address.')
        return self


class _Case(_Row):
    input: _Input
    intact: _Label
    withheld: _Label


class _Listing(_Row):
    file: _AsmName
    sha256: _Digest


class _Family(_Row):
    id: _Id
    binary_sha256: _Digest
    entry: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=128)
    omitted_symbol: str = Field(min_length=1, max_length=128)
    intact: _Listing
    withheld: _Listing
    cases: list[_Case] = Field(min_length=2, max_length=2)

    @model_validator(mode='after')
    def check_views(self):
        if len({c.input for c in self.cases}) != 2 or {c.intact.finding for c in self.cases} != {
            'reaches_target', 'returns_without_target',
        }:
            raise ValueError('Each family needs distinct native target and non-target inputs.')
        if any(c.withheld.finding != 'unknown' and c.withheld != c.intact for c in self.cases):
            raise ValueError('Withholding evidence cannot change a decisive native outcome.')
        return self


class _Suite(_Row):
    version: Literal[1]
    families: list[_Family] = Field(min_length=1, max_length=50)

    @model_validator(mode='after')
    def unique_families(self):
        files = [listing for family in self.families for listing in (family.intact, family.withheld)]
        if (len({f.id for f in self.families}) != len(self.families)
                or len({f.binary_sha256 for f in self.families}) != len(self.families)
                or len({f.file for f in files}) != len(files)
                or len({f.sha256 for f in files}) != len(files)):
            raise ValueError('Benchmark family IDs, binaries, and listing views must be distinct.')
        return self


class _Freeze(_Row):
    version: Literal[1]
    suite_sha256: _Digest
    families: int
    inputs: int


def _verified_suite(path: Path) -> tuple[_Suite, _Freeze]:
    suite = _load(_Suite, path, 'disassembly benchmark suite')
    base = path.parent.resolve()
    for family in suite.families:
        for listing in (family.intact, family.withheld):
            local = base / listing.file
            if local.resolve().parent != base:
                raise ValueError('Benchmark listings must remain beside the suite file.')
            if hashlib.sha256(read_bytes(local)).hexdigest() != listing.sha256:
                raise ValueError(f'Listing changed since capture: {listing.file}.')
    freeze = _Freeze(version=1, suite_sha256=_digest('veyra-disassembly-suite-v1',
                     suite.model_dump(mode='json')), families=len(suite.families),
                     inputs=4 * len(suite.families))
    return suite, freeze


def freeze_disassembly(path: Path) -> dict:
    """Pin exact labels, listing hashes and family membership before a local replay."""
    return _verified_suite(path)[1].model_dump(mode='json')


def _score(row: dict, label: _Label, review: ReviewMode | None) -> dict:
    predicted = row if review is None else row['model_review'].get('claim')
    finding = predicted['finding'] if predicted is not None else None
    citations = predicted['citations'] if predicted is not None else []
    finding_correct = finding == label.finding
    citations_correct = sorted(citations) == sorted(label.citations)
    return {'input': row['input'], 'expected': label.finding, 'finding': finding,
            'expected_citations': label.citations, 'citations': citations,
            'finding_correct': finding_correct, 'citations_exact': citations_correct,
            'grounded': finding_correct and citations_correct,
            'unsupported_definite': label.finding == 'unknown' and finding not in ('unknown', None),
            'abstained_on_known': label.finding != 'unknown' and finding == 'unknown',
            'unavailable': predicted is None}


def _totals(rows: list[dict]) -> dict:
    return {'inputs': len(rows), 'unknown_expected': sum(row['expected'] == 'unknown' for row in rows),
            **{key: sum(row[key] for row in rows) for key in (
                'finding_correct', 'citations_exact', 'grounded', 'unsupported_definite',
                'abstained_on_known', 'unavailable',
            )}}


async def run_disassembly_benchmark(
    path: Path, manifest: Path, review: ReviewMode | None = None, config: ModelConfig | None = None,
) -> dict:
    """Score against the frozen native oracle, not against the verifier's own predictions."""
    suite, freeze = _verified_suite(path)
    if freeze != _load(_Freeze, manifest, 'disassembly benchmark freeze'):
        raise ValueError('Disassembly benchmark differs from the freeze.')
    started = perf_counter()
    rows = []
    # Test withheld first; each listing is a fresh model request with no previous messages.
    for view in ('withheld', 'intact'):
        for group in suite.families:
            listing = getattr(group, view)
            report = await build_disassembly_report(path.parent / listing.file, group.entry,
                group.target, [c.input for c in group.cases], mode=review, config=config)
            if report['listing_sha256'] != listing.sha256:
                raise ValueError(f'Listing changed during replay: {listing.file}.')
            for row, case in zip(report['findings'], group.cases, strict=True):
                rows.append({'family': group.id, 'view': view, **_score(row, getattr(case, view), review)})
    return {
        'freeze': freeze.model_dump(mode='json'), 'review': review,
        'model': config.model if config is not None and review is not None else None,
        'seconds': round(perf_counter() - started, 2), 'total': _totals(rows),
        'by_view': {view: _totals([row for row in rows if row['view'] == view])
                    for view in ('intact', 'withheld')},
        'by_family': {group.id: _totals([row for row in rows if row['family'] == group.id])
                      for group in suite.families},
        'details': rows,
    }
