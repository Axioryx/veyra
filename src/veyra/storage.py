import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .evidence import Kind, Observation, iso, normalize

_SCHEMA = '''
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS indicators (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, value TEXT NOT NULL,
    UNIQUE(kind, value)
);
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY, indicator_id INTEGER NOT NULL REFERENCES indicators(id),
    source TEXT NOT NULL, source_ref TEXT NOT NULL, group_key TEXT NOT NULL,
    signal TEXT NOT NULL, event_at TEXT NOT NULL, available_at TEXT NOT NULL,
    licence TEXT NOT NULL, UNIQUE(source, source_ref)
);
CREATE INDEX IF NOT EXISTS evidence_timeline
ON evidence(indicator_id, group_key, available_at, event_at);
CREATE TABLE IF NOT EXISTS artifacts (
    sha256 TEXT PRIMARY KEY, captured_at TEXT NOT NULL, metadata TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS investigations (
    id INTEGER PRIMARY KEY, indicator_id INTEGER NOT NULL REFERENCES indicators(id),
    group_key TEXT NOT NULL, cutoff TEXT NOT NULL, state TEXT NOT NULL
        CHECK(state IN ('scoped', 'draft', 'reviewed')),
    backend TEXT, draft TEXT, review TEXT
);
CREATE TABLE IF NOT EXISTS scope (
    investigation_id INTEGER NOT NULL REFERENCES investigations(id),
    evidence_id INTEGER NOT NULL REFERENCES evidence(id),
    PRIMARY KEY (investigation_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, investigation_id INTEGER NOT NULL REFERENCES investigations(id),
    timestamp TEXT NOT NULL, event TEXT NOT NULL
);
PRAGMA user_version = 1;
COMMIT;
'''


@contextmanager
def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys = ON')
        db.execute('PRAGMA journal_mode = WAL')
        version = db.execute('PRAGMA user_version').fetchone()[0]
        if version == 0:
            db.executescript(_SCHEMA)
        elif version != 1:
            raise ValueError('Database schema is not supported by this version.')
        with db:
            yield db


def ingest(db: sqlite3.Connection, observations: list[Observation]) -> int:
    inserted = 0
    for record in observations:
        indicator_id = _indicator(db, record.kind, record.value, create=True)
        observed = (indicator_id, record.group_key, record.signal, iso(record.event_at),
                    record.licence)
        prior = db.execute('''SELECT indicator_id, group_key, signal, event_at, licence
                              FROM evidence WHERE source = ? AND source_ref = ?''',
                           (record.source, record.source_ref)).fetchone()
        if prior is not None:
            if tuple(prior) != observed:
                raise ValueError('Archive conflicts with an immutable source record.')
            continue  # Reimport must not rewrite the original availability timestamp.
        db.execute('''INSERT INTO evidence
                     (indicator_id, group_key, signal, event_at, licence,
                      source, source_ref, available_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                   (*observed, record.source, record.source_ref, iso(record.available_at)))
        inserted += 1
    return inserted


def _indicator(db, kind: Kind, value: str, *, create=False) -> int:
    value = normalize(kind, value)
    if create:
        db.execute('INSERT OR IGNORE INTO indicators(kind, value) VALUES (?, ?)', (kind, value))
    row = db.execute('SELECT id FROM indicators WHERE kind = ? AND value = ?',
                     (kind, value)).fetchone()
    if row is None:
        raise ValueError('Indicator not present in the local archive.')
    return row['id']


def lookup(db, kind: Kind, value: str) -> list[dict]:
    indicator_id = _indicator(db, kind, value)
    return [dict(row) for row in db.execute('''SELECT * FROM evidence WHERE indicator_id = ?
                                               ORDER BY event_at, id LIMIT 500''',
                                            (indicator_id,))]


def scope(db, kind: Kind, value: str, group: str, cutoff: datetime, limit: int) -> int:
    indicator_id = _indicator(db, kind, value)
    time = iso(cutoff)
    rows = db.execute('''SELECT id FROM evidence WHERE indicator_id = ? AND group_key = ?
                         AND available_at <= ? AND event_at <= ?
                         ORDER BY available_at, id LIMIT ?''',
                      (indicator_id, group, time, time, limit + 1)).fetchall()
    if not rows:
        raise ValueError('No evidence for this case at the specified cutoff.')
    if len(rows) > limit:
        raise ValueError('Case exceeds the evidence budget; narrow the cutoff.')
    ident = db.execute('''INSERT INTO investigations(indicator_id, group_key, cutoff, state)
                         VALUES (?, ?, ?, 'scoped')''', (indicator_id, group, time)).lastrowid
    db.executemany('INSERT INTO scope VALUES (?, ?)', ((ident, row['id']) for row in rows))
    _audit(db, ident, 'scoped')
    return ident


def _audit(db, ident: int, event: str):
    db.execute('INSERT INTO audit(investigation_id, timestamp, event) VALUES (?, ?, ?)',
               (ident, iso(datetime.now(UTC)), event))


def investigation(db, ident: int) -> dict:
    row = db.execute('''SELECT j.*, i.kind, i.value FROM investigations j
                        JOIN indicators i ON i.id = j.indicator_id WHERE j.id = ?''',
                     (ident,)).fetchone()
    if row is None:
        raise ValueError('Investigation not found.')
    result = dict(row)
    for name in ('draft', 'review'):
        result[name] = json.loads(result[name]) if result[name] else None
    result['evidence'] = [dict(item) for item in db.execute('''SELECT e.* FROM evidence e
        JOIN scope s ON e.id = s.evidence_id WHERE s.investigation_id = ?
        ORDER BY e.event_at, e.id''', (ident,))]
    result['audit'] = [dict(item) for item in db.execute('''SELECT timestamp, event FROM audit
        WHERE investigation_id = ? ORDER BY id''', (ident,))]
    return result


def transition(db, ident: int, state: str, next_state: str, payload: dict, backend=None):
    if (state, next_state) == ('scoped', 'draft'):
        changed = db.execute('''UPDATE investigations SET state = 'draft', draft = ?, backend = ?
                               WHERE id = ? AND state = 'scoped' ''',
                             (json.dumps(payload), backend, ident)).rowcount
    elif (state, next_state) == ('draft', 'reviewed'):
        changed = db.execute('''UPDATE investigations SET state = 'reviewed', review = ?
                               WHERE id = ? AND state = 'draft' ''',
                             (json.dumps(payload), ident)).rowcount
    else:
        raise ValueError('Invalid investigation transition.')
    if not changed:
        raise ValueError(f'Investigation must be in {state} state.')
    _audit(db, ident, next_state)


def record_artifact(db, analysis: dict):
    sha256 = analysis['hashes']['sha256']
    db.execute('INSERT OR IGNORE INTO artifacts VALUES (?, ?, ?)',
               (sha256, iso(datetime.now(UTC)), json.dumps(analysis)))


def artifact(db, sha256: str) -> dict:
    sha256 = normalize('sha256', sha256)
    row = db.execute('SELECT captured_at, metadata FROM artifacts WHERE sha256 = ?',
                     (sha256,)).fetchone()
    if row is None:
        raise ValueError('Artifact not found in the local database.')
    return {'captured_at': row['captured_at'], 'analysis': json.loads(row['metadata'])}


def backup(path: Path, destination: Path):
    if path.resolve() == destination.resolve():
        raise ValueError('Backup destination must differ from the database.')
    if not path.is_file():
        raise ValueError('Source database does not exist.')
    with connect(path) as source:
        with destination.open('xb'):
            pass
        try:
            with closing(sqlite3.connect(destination)) as target:
                source.backup(target)
        except sqlite3.Error:
            destination.unlink(missing_ok=True)
            raise
