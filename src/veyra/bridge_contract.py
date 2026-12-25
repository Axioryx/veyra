"""Version 1 of the local, typed program-behaviour contract."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Id = Annotated[str, StringConstraints(pattern=r'^[a-zA-Z0-9_@.:-]{1,100}$')]
Address = Annotated[str, StringConstraints(pattern=r'^@[0-9a-f]{1,16}$')]
Text = Annotated[str, StringConstraints(min_length=1, max_length=1600)]
I32 = Annotated[int, Field(ge=-(2**31), le=2**31 - 1)]
Scalar = int | bool | Text | None
Value = Scalar | Annotated[list[Scalar], Field(max_length=64)]
Kind = Literal['arithmetic', 'register', 'memory', 'flag', 'branch', 'helper', 'helper_return',
               'composition', 'outcome', 'buffer', 'api', 'termination', 'trace_audit']


class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, hide_input_in_errors=True)


class Evidence(_Record):
    id: Id
    kind: Literal['instruction', 'static', 'recorded', 'card', 'intermediate']
    address: Address | None = None
    text: Text


class Slot(_Record):
    id: Id
    kind: Kind
    description: Text | None = None


class Task(_Record):
    version: Literal[1] = 1
    id: Id
    track: Literal['synthetic', 'compiled', 'cross-function']
    architecture: Literal['x86-64', 'x86']
    compiler: Text | None = None
    optimization: Id | None = None
    inputs: list[I32] = Field(min_length=1, max_length=8)
    entry: Id | None = None
    disassembly: str | None = Field(default=None, min_length=1, max_length=16000)
    pseudocode: str | None = Field(default=None, min_length=1, max_length=12000)
    evidence: list[Evidence] = Field(min_length=1, max_length=64)
    slots: list[Slot] = Field(min_length=1, max_length=32)
    withheld: dict[Id, Text] = Field(default_factory=dict, max_length=16)
    symbols: dict[Id, list[Text]] = Field(default_factory=dict, max_length=16)
    input_details: dict[str, Value] = Field(default_factory=dict, max_length=16)

    @model_validator(mode='after')
    def unique_keys(self) -> Self:
        for name, values in [('inputs', self.inputs), ('evidence', [e.id for e in self.evidence]),
                             ('slots', [s.id for s in self.slots])]:
            if len(values) != len(set(values)):
                raise ValueError(f'Duplicate bridge {name}.')
        return self


class Claim(_Record):
    slot: Id
    value: Value
    mode: Literal['known', 'inferred', 'unknown']
    citations: list[Id] = Field(max_length=12)
    gap: Id | None = None
    symbols: list[Text] = Field(default_factory=list, max_length=12)
    confidence: Literal['low', 'medium', 'high'] | None = None


class PathClaims(_Record):
    input: I32
    claims: list[Claim] = Field(max_length=48)


class Answer(_Record):
    version: Literal[1] = 1
    paths: list[PathClaims] = Field(max_length=12)
    reconstruction: str | None = Field(default=None, min_length=1, max_length=4096)


class Case(_Record):
    family: Id
    task: Task
    reference: Answer
    group: Id | None = None
    view: Id = 'intact'
