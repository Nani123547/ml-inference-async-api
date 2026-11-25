from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

Measurement = Annotated[float, Field(gt=0, le=20, allow_inf_nan=False)]


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }]
        },
    )
    sepal_length: Measurement
    sepal_width: Measurement
    petal_length: Measurement
    petal_width: Measurement

    def features(self) -> list[float]:
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]


class PredictionResult(BaseModel):
    species: str
    probability: float
    model_version: str


class JobView(BaseModel):
    id: UUID
    status: Literal["queued", "running", "done", "failed"]
    input: PredictionInput
    result: PredictionResult | None
    error: str | None
    attempts: int
    max_attempts: int
    created_at: str
    updated_at: str
