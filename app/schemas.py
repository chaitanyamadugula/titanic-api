from typing import Literal

from pydantic import BaseModel, Field  # pyright: ignore[reportMissingImports]


class PassengerIn(BaseModel):
    pclass: int = Field(..., ge=1, le=3, description="Ticket class (1, 2, or 3)")
    age: float | None = Field(None, ge=0, le=120, description="Age in years")
    fare: float = Field(..., ge=0, description="Ticket fare")
    sex: Literal["male", "female"] = Field(..., description="Passenger sex")


class PredictionOut(BaseModel):
    survived: int = Field(..., ge=0, le=1)
    probability: float = Field(..., ge=0.0, le=1.0)