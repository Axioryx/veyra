import ipaddress
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
MAX_RECORDS = 10_000
Kind = Literal['domain', 'ip', 'sha256']
Signal = Literal['monitoring', 'corroboration', 'negative_control', 'external_indicator']
Licence = Literal['private', 'CC0-1.0', 'CC-BY-4.0']


def read_bytes(path: Path, limit: int = MAX_ARCHIVE_BYTES) -> bytes:
    if not path.is_file():
        raise ValueError('Supply a regular input file.')
    with path.open('rb') as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Input exceeds the configured byte limit.')
    return data


def iso(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError('Timestamps require an explicit UTC offset.')
    return value.astimezone(UTC).isoformat(timespec='microseconds')


def normalize(kind: Kind, value: str) -> str:
    value = value.strip()
    if kind == 'ip':
        if '%' in value:
            raise ValueError('Scoped IP addresses are not supported.')
        try:
            return str(ipaddress.ip_address(value))
        except ValueError:
            raise ValueError('Invalid IP indicator.') from None
    if kind == 'sha256':
        if not re.fullmatch(r'[0-9a-fA-F]{64}', value):
            raise ValueError('Invalid SHA-256 indicator.')
        return value.lower()
    try:
        value = value.removesuffix('.').encode('idna').decode('ascii').lower()
    except UnicodeError:
        raise ValueError('Invalid domain indicator.') from None
    label = r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?'
    if len(value) > 253 or not re.fullmatch(rf'{label}(?:\.{label})+', value):
        raise ValueError('Invalid domain indicator.')
    return value


class Observation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str = Field(pattern=r'^[a-z0-9][a-z0-9_.-]{0,63}$')
    source_ref: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')
    group_key: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$')
    kind: Kind
    value: str = Field(min_length=1, max_length=512)
    signal: Signal
    event_at: AwareDatetime
    available_at: AwareDatetime
    licence: Licence = 'private'

    @model_validator(mode='after')
    def normalized(self):
        self.value = normalize(self.kind, self.value)
        if self.available_at < self.event_at:
            raise ValueError('Availability must not precede the observation.')
        return self


def load_native(path: Path) -> list[Observation]:
    observations = []
    for number, record in enumerate(read_bytes(path).splitlines(), 1):
        if not record.strip():
            continue
        if len(observations) == MAX_RECORDS:
            raise ValueError('Archive has too many records.')
        try:
            observations.append(Observation.model_validate_json(record))
        except ValueError:
            raise ValueError(f'Invalid observation on JSONL line {number}.') from None
    return observations


def load_threatfox(path: Path, *, available_at: datetime) -> list[Observation]:
    """Load a saved ThreatFox get_iocs JSON response; no network access."""
    iso(available_at)
    try:
        payload = json.loads(read_bytes(path))
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError('Invalid ThreatFox JSON response.') from None
    if not isinstance(payload, dict) or payload.get('query_status') != 'ok':
        raise ValueError('Archive is not a successful ThreatFox get_iocs response.')
    records = payload.get('data')
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise ValueError('ThreatFox data must be a bounded array.')
    observations = []
    for index, row in enumerate(records, 1):
        try:
            ref = str(row['id'])
            raw = row['ioc']
            source_kind = row['ioc_type']
            if source_kind == 'domain':
                kind, value = 'domain', raw
            elif source_kind == 'ip:port':
                host, port = raw.rsplit(':', 1)
                if not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
                    raise ValueError('Invalid port.')
                kind, value = 'ip', host.removeprefix('[').removesuffix(']')
            elif source_kind == 'sha256_hash':
                kind, value = 'sha256', raw
            else:
                continue
            event_at = datetime.strptime(row['first_seen'], '%Y-%m-%d %H:%M:%S UTC')
            observations.append(Observation(
                source='threatfox', source_ref=ref, group_key=f'threatfox-{ref}',
                kind=kind, value=value, signal='external_indicator',
                event_at=event_at.replace(tzinfo=UTC), available_at=available_at,
            ))
        except (AttributeError, KeyError, TypeError, ValueError):
            raise ValueError(f'Invalid supported ThreatFox record at index {index}.') from None
    return observations
