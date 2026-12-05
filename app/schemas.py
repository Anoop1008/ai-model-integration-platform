"""Request/response contracts. Pydantic v2 rejects bad input with a 422 before
any preprocessing or model code runs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChurnRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tenure_months": 5,
                    "monthly_charges": 95.5,
                    "total_charges": 477.5,
                    "support_tickets": 4,
                    "contract_type": "month-to-month",
                }
            ]
        },
    )

    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(gt=0, le=500)
    total_charges: float = Field(ge=0)
    support_tickets: int = Field(ge=0, le=50)
    contract_type: Literal["month-to-month", "one-year", "two-year"]


class ChurnResponse(BaseModel):
    request_id: str
    prediction: Literal["Churn", "Retain"]
    confidence_score: float
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    inference_latency_ms: float
    model_version: str


# ---- Retention advisor (/advisor) --------------------------------------------------------------


class AdvisorPrediction(BaseModel):
    prediction: Literal["Churn", "Retain"]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    threshold: float


class Driver(BaseModel):
    feature: str
    label: str
    value: str
    typical: str
    impact_points: float = Field(description="Change in churn probability (percentage points) if only this feature were typical")


class Source(BaseModel):
    id: str
    doc: str
    title: str
    text: str
    score: float


class Action(BaseModel):
    action: str
    source_id: str
    source_title: str


class Advice(BaseModel):
    summary: str
    key_drivers: list[str]
    actions: list[Action]
    caveat: str


class AdvisorMeta(BaseModel):
    mode: Literal["llm", "fallback"]
    reason: str | None = Field(description="Why the fallback was used: not_configured, llm_error or invalid_output")
    model: str | None
    cached: bool
    retrieval: Literal["hybrid", "keyword"]
    prompt_version: str
    tokens: dict | None
    latency_ms: float


class AdvisorResponse(BaseModel):
    prediction: AdvisorPrediction
    drivers: list[Driver]
    sources: list[Source]
    advice: Advice
    meta: AdvisorMeta


# ---- Analyst agent (/analyst/ask) ----------------------------------------------------------------


class AnalystRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True,
                              json_schema_extra={"examples": [{"question": "Is there input drift right now?"}]})

    # Input guardrail: one short question. Long inputs are where injected instructions hide.
    question: str = Field(min_length=1, max_length=300)


class AnalystStep(BaseModel):
    step: int
    tool: str
    args: dict
    ok: bool
    result: dict


class AnalystResponse(BaseModel):
    answer: str
    mode: Literal["agent", "fallback"]
    reason: str | None = Field(description="Why the fallback was used: not_configured, llm_error or limit_reached")
    model: str | None
    steps: list[AnalystStep]
    tool_calls: int
    tokens: dict
    latency_ms: float
