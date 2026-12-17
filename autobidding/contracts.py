"""Request contracts for pConv, campaign settings and auction feedback."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: Annotated[int, Field(strict=True, ge=0, le=10**12)]
    campaign: Category
    cat1: Category
    cat2: Category
    cat3: Category
    cat4: Category
    cat5: Category
    cat6: Category
    cat7: Category
    cat8: Category
    cat9: Category


class PredictionResponse(BaseModel):
    pconv: float = Field(ge=0, le=1)
    model_version: str
    horizon_days: int = 30


Money = Annotated[
    int,
    Field(
        strict=True, ge=0, le=10**12, description="Целые миллионные доли условной денежной единицы"
    ),
]
Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CampaignConfig(StrictModel):
    daily_budget_micros: Money = Field(gt=0)
    base_bid_micros: Money = Field(gt=0)
    max_bid_micros: Money = Field(gt=0)
    # Training prevalence from reports/models/run.json; fixed before serving.
    reference_pconv: float = Field(
        default=0.04891900885103877,
        gt=0,
        le=1,
        allow_inf_nan=False,
        strict=True,
        description="Опорная вероятность для расчёта ставки",
    )
    alpha: float = Field(default=0.1, ge=0, le=10, allow_inf_nan=False, strict=True)

    @model_validator(mode="after")
    def limits(self):
        if (
            self.base_bid_micros > self.max_bid_micros
            or self.max_bid_micros > self.daily_budget_micros
        ):
            raise ValueError("base_bid <= max_bid <= daily_budget is required")
        return self


class RoundRequest(StrictModel):
    round_id: Identifier = Field(
        description="Уникальный ID аукциона внутри кампании; сохраняется при повторах"
    )
    context: PredictionRequest


class AuctionOutcome(StrictModel):
    won: Annotated[bool, Field(strict=True)]
    cost_micros: Money

    @model_validator(mode="after")
    def no_spend_on_loss(self):
        if not self.won and self.cost_micros:
            raise ValueError("A lost auction must have zero cost")
        return self


class RewardRequest(StrictModel):
    converted: Annotated[bool, Field(strict=True)]
    conversion_id: Identifier | None = None
    conversion_at: float | None = Field(
        default=None,
        ge=0,
        le=10**12,
        allow_inf_nan=False,
        strict=True,
        description="Unix-время конверсии, не время поступления обратной связи",
    )

    @model_validator(mode="after")
    def conversion_fields(self):
        if self.converted and (self.conversion_id is None or self.conversion_at is None):
            raise ValueError("A conversion needs its ID and occurrence time")
        if not self.converted and (
            self.conversion_id is not None or self.conversion_at is not None
        ):
            raise ValueError("A negative result cannot include a conversion")
        return self
