from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .evidence import read_bytes


class TrainingPlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_model: str = Field(pattern=r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$', max_length=160)
    method: Literal['lora', 'qlora']
    device: Literal['cpu', 'cuda']
    rank: int = Field(ge=1, le=128)
    alpha: int = Field(ge=1, le=256)
    max_sequence_length: int = Field(ge=128, le=32768)
    epochs: int = Field(ge=1, le=20)
    learning_rate: float = Field(gt=0, le=0.01)

    @model_validator(mode='after')
    def compatibility(self):
        if self.method == 'qlora' and self.device != 'cuda':
            raise ValueError('This QLoRA plan requires a CUDA training device.')
        return self


def read_plan(path: Path) -> TrainingPlan:
    try:
        return TrainingPlan.model_validate_json(read_bytes(path, 64 * 1024))
    except ValueError:
        raise ValueError('Invalid training plan; check the documented method and limits.') from None
